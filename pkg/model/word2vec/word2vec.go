// Copyright © 2020 wego authors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package word2vec

import (
	"context"
	"fmt"
	"io"
	"math"
	"math/rand"
	"sync"
	"sync/atomic"
	"time"

	"golang.org/x/sync/semaphore"

	"github.com/e-gun/wego/pkg/corpus"
	"github.com/e-gun/wego/pkg/corpus/fs"
	"github.com/e-gun/wego/pkg/corpus/memory"
	"github.com/e-gun/wego/pkg/model"
	"github.com/e-gun/wego/pkg/model/modelutil"
	"github.com/e-gun/wego/pkg/model/modelutil/matrix"
	"github.com/e-gun/wego/pkg/model/modelutil/subsample"
	"github.com/e-gun/wego/pkg/model/modelutil/vector"
	"github.com/e-gun/wego/pkg/util/clock"
	"github.com/e-gun/wego/pkg/util/verbose"
	"github.com/pkg/errors"
)

// atomicFloat64 provides lock-free float64 access via bit-cast uint64.
type atomicFloat64 struct{ v atomic.Uint64 }

func (a *atomicFloat64) Store(f float64) { a.v.Store(math.Float64bits(f)) }
func (a *atomicFloat64) Load() float64   { return math.Float64frombits(a.v.Load()) }

type word2vec struct {
	opts Options

	corpus corpus.Corpus

	param      *matrix.Matrix
	subsampler *subsample.Subsampler
	currentlr  atomicFloat64
	mod        mod
	optimizer  optimizer

	haltupdt        chan bool
	interationcount int
	latestnews      string

	verbose *verbose.Verbose
	Ctx     context.Context
}

func New(opts ...ModelOption) (model.ModelWithCtx, error) {
	options := DefaultOptions()
	for _, fn := range opts {
		fn(&options)
	}

	return NewForOptions(options)
}

func NewForOptions(opts Options) (model.ModelWithCtx, error) {
	// TODO: validate Options
	v := verbose.New(opts.Verbose)
	w := &word2vec{
		opts:    opts,
		verbose: v,
	}
	w.currentlr.Store(opts.Initlr)
	return w, nil
}

func (w *word2vec) OriginalTrain(r io.ReadSeeker) error {
	if w.opts.DocInMemory {
		w.corpus = memory.New(r, w.opts.ToLower, w.opts.MaxCount, w.opts.MinCount)
	} else {
		w.corpus = fs.New(r, w.opts.ToLower, w.opts.MaxCount, w.opts.MinCount)
	}

	if err := w.corpus.Load(nil, w.verbose, w.opts.LogBatch); err != nil {
		return err
	}

	dic, dim := w.corpus.Dictionary(), w.opts.Dim

	w.param = matrix.New(
		dic.Len(),
		dim,
		func(_ int, vec []float64) {
			for i := 0; i < dim; i++ {
				vec[i] = (rand.Float64() - 0.5) / float64(dim)
			}
		},
	)

	w.subsampler = subsample.New(dic, w.opts.SubsampleThreshold)

	switch w.opts.ModelType {
	case SkipGram:
		w.mod = newSkipGram(w.opts)
	case Cbow:
		w.mod = newCbow(w.opts)
	default:
		return errors.Errorf("invalid model: %s not in %s|%s", w.opts.ModelType, Cbow, SkipGram)
	}

	switch w.opts.OptimizerType {
	case NegativeSampling:
		w.optimizer = newNegativeSampling(
			w.corpus.Dictionary(),
			w.opts,
		)
	case HierarchicalSoftmax:
		w.optimizer = newHierarchicalSoftmax(
			w.corpus.Dictionary(),
			w.opts,
		)
	default:
		return errors.Errorf("invalid optimizer: %s not in %s|%s", w.opts.OptimizerType, NegativeSampling, HierarchicalSoftmax)
	}

	if w.opts.DocInMemory {
		if err := w.train(); err != nil {
			return err
		}
	} else {
		if err := w.batchTrain(); err != nil {
			return err
		}
	}
	return nil
}

func (w *word2vec) train() error {
	doc := w.corpus.IndexedDoc()
	indexPerThread := modelutil.IndexPerThread(
		w.opts.Goroutines,
		len(doc),
	)

	for i := 1; i <= w.opts.Iter; i++ {
		counter := new(modelutil.TrainCounter)
		counter.SetTotal(int64(len(doc)))
		clk := clock.New()
		go w.observe(counter, clk)

		sem := semaphore.NewWeighted(int64(w.opts.Goroutines))
		wg := &sync.WaitGroup{}

		for i := 0; i < w.opts.Goroutines; i++ {
			wg.Add(1)
			s, e := indexPerThread[i], indexPerThread[i+1]
			go w.trainPerThread(doc[s:e], counter, sem, wg)
		}

		wg.Wait()
	}
	return nil
}

func (w *word2vec) batchTrain() error {
	total := int64(w.corpus.Len())

	for i := 1; i <= w.opts.Iter; i++ {
		counter := new(modelutil.TrainCounter)
		counter.SetTotal(total)
		clk := clock.New()
		go w.observe(counter, clk)

		sem := semaphore.NewWeighted(int64(w.opts.Goroutines))
		wg := &sync.WaitGroup{}

		in := make(chan []int, w.opts.Goroutines)
		go w.corpus.BatchWords(in, w.opts.BatchSize)
		for doc := range in {
			wg.Add(1)
			go w.trainPerThread(doc, counter, sem, wg)
		}

		wg.Wait()
	}
	return nil
}

func (w *word2vec) OriginaltrainPerThread(
	doc []int,
	counter *modelutil.TrainCounter,
	sem *semaphore.Weighted,
	wg *sync.WaitGroup,
) error {
	defer func() {
		wg.Done()
		sem.Release(1)
	}()

	if err := sem.Acquire(context.Background(), 1); err != nil {
		return err
	}

	const batchSize = 256
	for pos, id := range doc {
		if w.subsampler.Trial(id) {
			w.mod.trainOne(doc, pos, w.currentlr.Load(), w.param, w.optimizer)
		}
		counter.Add(1)
		if (pos+1)%batchSize == 0 {
			time.Sleep(time.Microsecond * 10) // yield to let scheduler breathe
		}
	}

	return nil
}

func (w *word2vec) observe(counter *modelutil.TrainCounter, clk *clock.Clock) {
	for !counter.Done() {
		cnt := counter.Count()
		if int(cnt)%w.opts.UpdateLRBatch == 0 && cnt > 0 {
			lr := w.currentlr.Load()
			if lr < w.opts.MinLR {
				w.currentlr.Store(w.opts.MinLR)
			} else {
				w.currentlr.Store(w.opts.Initlr * (1.0 - float64(cnt)/float64(w.corpus.Len())))
			}
		}
		w.verbose.Do(func() {
			if int(cnt)%w.opts.LogBatch == 0 && cnt > 0 {
				fmt.Printf("trained %d words %v\r", cnt, clk.AllElapsed())
			}
		})
		time.Sleep(time.Millisecond * 50)
	}

	final := counter.Count()
	w.verbose.Do(func() {
		fmt.Printf("trained %d words %v\r\n", final, clk.AllElapsed())
	})
}

func (w *word2vec) Save(f io.Writer, typ vector.Type) error {
	return vector.Save(f, w.corpus.Dictionary(), w.WordVector(typ), w.verbose, w.opts.LogBatch)
}

func (w *word2vec) WordVector(typ vector.Type) *matrix.Matrix {
	var mat *matrix.Matrix
	dic := w.corpus.Dictionary()
	ng, ok := w.optimizer.(*negativeSampling)
	if typ == vector.Agg && ok {
		mat = matrix.New(dic.Len(), w.opts.Dim,
			func(row int, vec []float64) {
				for i := 0; i < w.opts.Dim; i++ {
					vec[i] = w.param.Slice(row)[i] + ng.ctx.Slice(row)[i]
				}
			},
		)
	} else {
		mat = matrix.New(dic.Len(), w.opts.Dim,
			func(row int, vec []float64) {
				for i := 0; i < w.opts.Dim; i++ {
					vec[i] = w.param.Slice(row)[i]
				}
			},
		)
	}
	return mat
}

//
// new
//

func (w *word2vec) InsertContext(ctx context.Context) {
	w.Ctx = ctx
}

//
// override
//

func (w *word2vec) Reporter(ct chan int, m chan string) {
	running := true
	for running {
		select {
		case <-w.haltupdt:
			running = false
		default:
			ct <- w.interationcount
			m <- w.latestnews
		}
	}
}

func (w *word2vec) Train(r io.ReadSeeker) error {
	if w.opts.DocInMemory {
		w.corpus = memory.New(r, w.opts.ToLower, w.opts.MaxCount, w.opts.MinCount)
	} else {
		w.corpus = fs.New(r, w.opts.ToLower, w.opts.MaxCount, w.opts.MinCount)
	}

	if err := w.corpus.Load(nil, w.verbose, w.opts.LogBatch); err != nil {
		return err
	}

	dic, dim := w.corpus.Dictionary(), w.opts.Dim

	w.param = matrix.New(
		dic.Len(),
		dim,
		func(_ int, vec []float64) {
			for i := 0; i < dim; i++ {
				vec[i] = (rand.Float64() - 0.5) / float64(dim)
			}
		},
	)

	w.subsampler = subsample.New(dic, w.opts.SubsampleThreshold)

	switch w.opts.ModelType {
	case SkipGram:
		w.mod = newSkipGram(w.opts)
	case Cbow:
		w.mod = newCbow(w.opts)
	default:
		return errors.Errorf("invalid model: %s not in %s|%s", w.opts.ModelType, Cbow, SkipGram)
	}

	switch w.opts.OptimizerType {
	case NegativeSampling:
		w.optimizer = newNegativeSampling(
			w.corpus.Dictionary(),
			w.opts,
		)
	case HierarchicalSoftmax:
		w.optimizer = newHierarchicalSoftmax(
			w.corpus.Dictionary(),
			w.opts,
		)
	default:
		return errors.Errorf("invalid optimizer: %s not in %s|%s", w.opts.OptimizerType, NegativeSampling, HierarchicalSoftmax)
	}

	w.haltupdt = make(chan bool)

	// uncomment when debugging
	// cannot run the wego bin unless you do: "fatal error: all goroutines are asleep - deadlock!"

	//ct := make(chan int)
	//msg := make(chan string)
	//go w.Reporter(ct, msg)
	//x := func() {
	//	for {
	//		select {
	//		case m := <-ct:
	//			fmt.Println(m)
	//		case m := <-msg:
	//			fmt.Println(m)
	//		}
	//
	//	}
	//}
	//go x()

	if w.opts.DocInMemory {
		if err := w.modifiedtrain(); err != nil {
			return err
		}
	} else {
		if err := w.modifiedbatchTrain(); err != nil {
			return err
		}
	}
	w.haltupdt <- true
	return nil
}

func (w *word2vec) modifiedtrain() error {
	doc := w.corpus.IndexedDoc()
	indexPerThread := modelutil.IndexPerThread(
		w.opts.Goroutines,
		len(doc),
	)

	for i := 1; i <= w.opts.Iter; i++ {
		w.interationcount = i
		counter := new(modelutil.TrainCounter)
		counter.SetTotal(int64(len(doc)))
		clk := clock.New()
		go w.modifiedobserve(counter, clk)

		sem := semaphore.NewWeighted(int64(w.opts.Goroutines))
		wg := &sync.WaitGroup{}

		for i := 0; i < w.opts.Goroutines; i++ {
			wg.Add(1)
			s, e := indexPerThread[i], indexPerThread[i+1]
			go w.trainPerThread(doc[s:e], counter, sem, wg)
		}

		wg.Wait()
	}
	return nil
}

func (w *word2vec) modifiedbatchTrain() error {
	total := int64(w.corpus.Len())

	for i := 1; i <= w.opts.Iter; i++ {
		w.interationcount = i
		counter := new(modelutil.TrainCounter)
		counter.SetTotal(total)
		clk := clock.New()
		go w.modifiedobserve(counter, clk)

		sem := semaphore.NewWeighted(int64(w.opts.Goroutines))
		wg := &sync.WaitGroup{}

		in := make(chan []int, w.opts.Goroutines)
		go w.corpus.BatchWords(in, w.opts.BatchSize)
		for doc := range in {
			wg.Add(1)
			go w.trainPerThread(doc, counter, sem, wg)
		}

		wg.Wait()
	}
	return nil
}

func (w *word2vec) modifiedobserve(counter *modelutil.TrainCounter, clk *clock.Clock) {
	for !counter.Done() {
		cnt := counter.Count()
		if int(cnt)%w.opts.UpdateLRBatch == 0 && cnt > 0 {
			lr := w.currentlr.Load()
			if lr < w.opts.MinLR {
				w.currentlr.Store(w.opts.MinLR)
			} else {
				w.currentlr.Store(w.opts.Initlr * (1.0 - float64(cnt)/float64(w.corpus.Len())))
			}
		}
		w.verbose.Do(func() {
			if int(cnt)%w.opts.LogBatch == 0 && cnt > 0 {
				w.latestnews = fmt.Sprintf("trained %d words %v", cnt, clk.AllElapsed())
			}
		})
		time.Sleep(time.Millisecond * 50)
	}

	final := counter.Count()
	w.verbose.Do(func() {
		w.latestnews = fmt.Sprintf("trained %d words %v", final, clk.AllElapsed())
	})
}

func (w *word2vec) trainPerThread(
	doc []int,
	counter *modelutil.TrainCounter,
	sem *semaphore.Weighted,
	wg *sync.WaitGroup,
) error {
	defer func() {
		wg.Done()
		sem.Release(1)
	}()

	if err := sem.Acquire(context.Background(), 1); err != nil {
		return err
	}

	const batchSize = 256
	for pos, id := range doc {
		select {
		case <-w.Ctx.Done():
			// fmt.Println("trainPerThread() reports Ctx.Done()")
			return nil
		default:
			if w.subsampler.Trial(id) {
				w.mod.trainOne(doc, pos, w.currentlr.Load(), w.param, w.optimizer)
			}
		}
		counter.Add(1)
		if (pos+1)%batchSize == 0 {
			time.Sleep(time.Microsecond * 10) // yield to let scheduler breathe
		}
	}

	return nil
}
