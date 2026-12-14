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

package co

import (
	"math"
	"runtime"
	"sync"

	"github.com/e-gun/wego/pkg/corpus/cooccurrence/encode"
)

// BuildParallel constructs co-occurrence counts from an indexed document
// by sharding across CPU cores.  Each goroutine writes to its own local map;
// results are merged into cooc on the caller's goroutine after all workers
// finish, so this function is NOT goroutine-safe with respect to `cooc`.
func BuildParallel(cooc *Cooccurrence, idoc []int, typ CountType, window int) {
	n := len(idoc)
	if n == 0 {
		return
	}

	workers := runtime.NumCPU()

	// Decide how many workers are actually useful.
	minWorkPerWorker := 5_000 // pairs that make goroutine overhead worthwhile
	maxWorkers := n / minWorkPerWorker
	if maxWorkers < 1 {
		maxWorkers = 1
	}
	if workers > maxWorkers {
		workers = maxWorkers
	}

	chunkSize := (n + workers - 1) / workers
	type localMap struct{ m map[uint64]float64 }
	results := make(chan localMap, workers)

	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		start := w * chunkSize
		end := start + chunkSize
		if start >= n {
			break
		}
		if end > n {
			end = n
		}

		wg.Add(1)
		go func(s, e int) {
			defer wg.Done()
			m := make(map[uint64]float64)
			for i := s; i < e; i++ {
				for j := i + 1; j < n && j <= i+window; j++ {
					enc := encode.EncodeBigram(uint64(idoc[i]), uint64(idoc[j]))
					switch typ {
					case Increment:
						m[enc] += 1
					case Proximity:
						diff := idoc[i] - idoc[j]
						if diff != 0 {
							m[enc] += 1.0 / math.Abs(float64(diff))
						}
					}
				}
			}
			results <- localMap{m: m}
		}(start, end)
	}

	wg.Wait()
	close(results)

	// Merge results sequentially into the target Cooccurrence.
	for res := range results {
		for k, v := range res.m {
			cooc.ma[k] += v
		}
	}
}
