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

package lexvec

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
	co "github.com/e-gun/wego/pkg/corpus/cooccurrence"
	"github.com/e-gun/wego/pkg/corpus/cooccurrence/encode"
	"github.com/e-gun/wego/pkg/corpus/fs"
	"github.com/e-gun/wego/pkg/corpus/memory"
	"github.com/e-gun/wego/pkg/model"
	"github.com/e-gun/wego/pkg/model/modelutil"
	"github.com/e-gun/wego/pkg/model/modelutil/matrix"
	"github.com/e-gun/wego/pkg/model/modelutil/subsample"
	"github.com/e-gun/wego/pkg/model/modelutil/vector"
	"github.com/e-gun/wego/pkg/util/clock"
	"github.com/e-gun/wego/pkg/util/verbose"
)

// atomicFloat64 provides lock-free float64 access via bit-cast uint64.
type atomicFloat64 struct{ v atomic.Uint64 }

func (a *atomicFloat64) Store(f float64) { a.v.Store(math.Float64bits(f)) }
func (a *atomicFloat64) Load() float64   { return math.Float64frombits(a.v.Load()) }

type lexvec struct {
	opts Options

	corpus corpus.Corpus

	param      *matrix.Matrix
	subsampler *subsample.Subsampler
	currentlr  atomicFloat64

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
	l := &lexvec{
		opts:    opts,
		verbose: v,
	}
	l.currentlr.Store(opts.Initlr)
	return l, nil
}

func (l *lexvec) OriginalTrain(r io.ReadSeeker) error {
	if l.opts.DocInMemory {
		l.corpus = memory.New(r, l.opts.ToLower, l.opts.MaxCount, l.opts.MinCount)
	} else {
		l.corpus = fs.New(r, l.opts.ToLower, l.opts.MaxCount, l.opts.MinCount)
	}

	if err := l.corpus.Load(
		&corpus.WithCooccurrence{
			CountType: co.Increment,
			Window:    l.opts.Window,
		},
		l.verbose, l.opts.BatchSize,
	); err != nil {
		return err
	}

	dic, dim := l.corpus.Dictionary(), l.opts.Dim

	l.param = matrix.New(
		dic.Len()*2,
		dim,
		func(_ int, vec []float64) {
			for i := 0; i < dim; i++ {
				vec[i] = (rand.Float64() - 0.5) / float64(dim)
			}
		},
	)

	l.subsampler = subsample.New(dic, l.opts.SubsampleThreshold)

	if l.opts.DocInMemory {
		if err := l.train(); err != nil {
			return err
		}
	} else {
		if err := l.batchTrain(); err != nil {
			return err
		}
	}
	return nil
}

func (l *lexvec) train() error {
	items, err := l.makeItems(l.corpus.Cooccurrence())
	if err != nil {
		return err
	}

	doc := l.corpus.IndexedDoc()
	indexPerThread := modelutil.IndexPerThread(
		l.opts.Goroutines,
		len(doc),
	)

	for i := 1; i <= l.opts.Iter; i++ {
		counter := new(modelutil.TrainCounter)
		counter.SetTotal(int64(len(doc)))
		clk := clock.New()
		go l.observe(counter, clk)

		sem := semaphore.NewWeighted(int64(l.opts.Goroutines))
		wg := &sync.WaitGroup{}

		for i := 0; i < l.opts.Goroutines; i++ {
			wg.Add(1)
			s, e := indexPerThread[i], indexPerThread[i+1]
			go l.trainPerThread(doc[s:e], items, counter, sem, wg)
		}

		wg.Wait()
	}
	return nil
}

func (l *lexvec) batchTrain() error {
	items, err := l.makeItems(l.corpus.Cooccurrence())
	if err != nil {
		return err
	}

	total := int64(l.corpus.Len())

	for i := 1; i <= l.opts.Iter; i++ {
		counter := new(modelutil.TrainCounter)
		counter.SetTotal(total)
		clk := clock.New()
		go l.observe(counter, clk)

		sem := semaphore.NewWeighted(int64(l.opts.Goroutines))
		wg := &sync.WaitGroup{}

		in := make(chan []int, l.opts.Goroutines)
		go l.corpus.BatchWords(in, l.opts.BatchSize)
		for doc := range in {
			wg.Add(1)
			go l.trainPerThread(doc, items, counter, sem, wg)
		}

		wg.Wait()
	}
	return nil
}

func (l *lexvec) originaltrainPerThread(
	doc []int,
	items map[uint64]float64,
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
		if l.subsampler.Trial(id) {
			l.trainOne(doc, pos, items)
		}
		counter.Add(1)
		if (pos+1)%batchSize == 0 {
			time.Sleep(time.Microsecond * 10)
		}
	}

	return nil
}

func (l *lexvec) trainOne(doc []int, pos int, items map[uint64]float64) {
	dic := l.corpus.Dictionary()
	del := modelutil.NextRandom(l.opts.Window)
	for a := del; a < l.opts.Window*2+1-del; a++ {
		if a == l.opts.Window {
			continue
		}
		c := pos - l.opts.Window + a
		if c < 0 || c >= len(doc) {
			continue
		}
		enc := encode.EncodeBigram(uint64(doc[pos]), uint64(doc[c]))
		l.update(doc[pos], doc[c], items[enc])
		for n := 0; n < l.opts.NegativeSampleSize; n++ {
			sample := modelutil.NextRandom(dic.Len())
			enc := encode.EncodeBigram(uint64(doc[pos]), uint64(sample))
			l.update(doc[pos], sample+dic.Len(), items[enc])
		}
	}
}

func (l *lexvec) update(l1, l2 int, f float64) {
	var diff float64
	for i := 0; i < l.opts.Dim; i++ {
		diff += l.param.Slice(l1)[i] * l.param.Slice(l2)[i]
	}
	diff = (diff - f) * l.currentlr.Load()
	for i := 0; i < l.opts.Dim; i++ {
		t1 := diff * l.param.Slice(l2)[i]
		t2 := diff * l.param.Slice(l1)[i]
		l.param.Slice(l1)[i] -= t1
		l.param.Slice(l2)[i] -= t2
	}
}

func (l *lexvec) observe(counter *modelutil.TrainCounter, clk *clock.Clock) {
	for !counter.Done() {
		cnt := counter.Count()
		if int(cnt)%l.opts.UpdateLRBatch == 0 && cnt > 0 {
			lr := l.currentlr.Load()
			if lr < l.opts.MinLR {
				l.currentlr.Store(l.opts.MinLR)
			} else {
				l.currentlr.Store(l.opts.Initlr * (1.0 - float64(cnt)/float64(l.corpus.Len())))
			}
		}
		l.verbose.Do(func() {
			if int(cnt)%l.opts.LogBatch == 0 && cnt > 0 {
				fmt.Printf("trained %d words %v\r", cnt, clk.AllElapsed())
			}
		})
		time.Sleep(time.Millisecond * 50)
	}

	final := counter.Count()
	l.verbose.Do(func() {
		fmt.Printf("trained %d words %v\r\n", final, clk.AllElapsed())
	})
}

func (l *lexvec) Save(f io.Writer, typ vector.Type) error {
	return vector.Save(f, l.corpus.Dictionary(), l.WordVector(typ), l.verbose, l.opts.LogBatch)
}

func (l *lexvec) WordVector(typ vector.Type) *matrix.Matrix {
	var mat *matrix.Matrix
	dic := l.corpus.Dictionary()
	if typ == vector.Agg {
		mat = matrix.New(dic.Len(), l.opts.Dim,
			func(row int, vec []float64) {
				for i := 0; i < l.opts.Dim; i++ {
					vec[i] = l.param.Slice(row)[i]
				}
			},
		)
	} else {
		dic := l.corpus.Dictionary()
		mat = matrix.New(dic.Len(), l.opts.Dim,
			func(row int, vec []float64) {
				for i := 0; i < l.opts.Dim; i++ {
					vec[i] = l.param.Slice(row)[i] + l.param.Slice(row + dic.Len())[i]
				}
			},
		)
	}
	return mat
}

//
// new
//

func (l *lexvec) InsertContext(ctx context.Context) {
	l.Ctx = ctx
}

//
// modificaitons
//

func (l *lexvec) Reporter(ct chan int, m chan string) {
	running := true
	for running {
		select {
		case <-l.haltupdt:
			running = false
		default:
			ct <- l.interationcount
			m <- l.latestnews
		}
	}
}

func (l *lexvec) Train(r io.ReadSeeker) error {
	if l.opts.DocInMemory {
		l.corpus = memory.New(r, l.opts.ToLower, l.opts.MaxCount, l.opts.MinCount)
	} else {
		l.corpus = fs.New(r, l.opts.ToLower, l.opts.MaxCount, l.opts.MinCount)
	}

	if err := l.corpus.Load(
		&corpus.WithCooccurrence{
			CountType: co.Increment,
			Window:    l.opts.Window,
		},
		l.verbose, l.opts.BatchSize,
	); err != nil {
		return err
	}

	dic, dim := l.corpus.Dictionary(), l.opts.Dim

	l.param = matrix.New(
		dic.Len()*2,
		dim,
		func(_ int, vec []float64) {
			for i := 0; i < dim; i++ {
				vec[i] = (rand.Float64() - 0.5) / float64(dim)
			}
		},
	)

	l.haltupdt = make(chan bool)

	l.subsampler = subsample.New(dic, l.opts.SubsampleThreshold)

	if l.opts.DocInMemory {
		if err := l.modifiedtrain(); err != nil {
			return err
		}
	} else {
		if err := l.modifiedbatchTrain(); err != nil {
			return err
		}
	}
	l.haltupdt <- true
	return nil
}

func (l *lexvec) modifiedtrain() error {
	items, err := l.makeItems(l.corpus.Cooccurrence())
	if err != nil {
		return err
	}

	doc := l.corpus.IndexedDoc()
	indexPerThread := modelutil.IndexPerThread(
		l.opts.Goroutines,
		len(doc),
	)

	for i := 1; i <= l.opts.Iter; i++ {
		l.interationcount = i
		counter := new(modelutil.TrainCounter)
		counter.SetTotal(int64(len(doc)))
		clk := clock.New()
		go l.modifiedobserve(counter, clk)

		sem := semaphore.NewWeighted(int64(l.opts.Goroutines))
		wg := &sync.WaitGroup{}

		for i := 0; i < l.opts.Goroutines; i++ {
			wg.Add(1)
			s, e := indexPerThread[i], indexPerThread[i+1]
			go l.trainPerThread(doc[s:e], items, counter, sem, wg)
		}

		wg.Wait()
	}
	return nil
}

func (l *lexvec) modifiedbatchTrain() error {
	items, err := l.makeItems(l.corpus.Cooccurrence())
	if err != nil {
		return err
	}

	total := int64(l.corpus.Len())

	for i := 1; i <= l.opts.Iter; i++ {
		l.interationcount = i
		counter := new(modelutil.TrainCounter)
		counter.SetTotal(total)
		clk := clock.New()
		go l.modifiedobserve(counter, clk)

		sem := semaphore.NewWeighted(int64(l.opts.Goroutines))
		wg := &sync.WaitGroup{}

		in := make(chan []int, l.opts.Goroutines)
		go l.corpus.BatchWords(in, l.opts.BatchSize)
		for doc := range in {
			wg.Add(1)
			go l.trainPerThread(doc, items, counter, sem, wg)
		}

		wg.Wait()
	}
	return nil
}

func (l *lexvec) modifiedobserve(counter *modelutil.TrainCounter, clk *clock.Clock) {
	for !counter.Done() {
		cnt := counter.Count()
		if int(cnt)%l.opts.UpdateLRBatch == 0 && cnt > 0 {
			lr := l.currentlr.Load()
			if lr < l.opts.MinLR {
				l.currentlr.Store(l.opts.MinLR)
			} else {
				l.currentlr.Store(l.opts.Initlr * (1.0 - float64(cnt)/float64(l.corpus.Len())))
			}
		}
		l.verbose.Do(func() {
			if int(cnt)%l.opts.LogBatch == 0 && cnt > 0 {
				l.latestnews = fmt.Sprintf("trained %d words %v", cnt, clk.AllElapsed())
			}
		})
		time.Sleep(time.Millisecond * 50)
	}

	final := counter.Count()
	l.verbose.Do(func() {
		l.latestnews = fmt.Sprintf("trained %d words %v", final, clk.AllElapsed())
	})
}

func (l *lexvec) trainPerThread(
	doc []int,
	items map[uint64]float64,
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
		case <-l.Ctx.Done():
			// fmt.Println("trainPerThread() reports Ctx.Done()")
			return nil
		default:
			if l.subsampler.Trial(id) {
				l.trainOne(doc, pos, items)
			}
		}
		counter.Add(1)
		if (pos+1)%batchSize == 0 {
			time.Sleep(time.Microsecond * 10)
		}
	}

	return nil
}
