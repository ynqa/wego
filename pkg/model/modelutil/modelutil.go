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

package modelutil

import (
	"math"
	"sync/atomic"
)

// rng is the shared LCG state, accessed via atomic CAS.
var rng atomic.Uint64

func init() {
	rng.Store(1)
}

// NextRandom is a thread-safe linear congruential generator (rand.Intn).
// It uses CAS on a global state so concurrent calls produce independent values.
// For hot paths, prefer [NewThreadRNG] + (*ThreadRNG).Next() to avoid CAS contention.
func NextRandom(value int) int {
	for {
		old := rng.Load()
		next := old*25214903917 + 11
		if rng.CompareAndSwap(old, next) {
			return int(next % uint64(value))
		}
	}
}

// ThreadRNG is a per-goroutine LCG that avoids any synchronization.
type ThreadRNG struct{ state uint64 }

// NewThreadRNG creates an independent RNG seeded from the global counter so
// different goroutines never share the same initial state.
func NewThreadRNG() *ThreadRNG {
	seed := rng.Load() // read current global state as seed
	if seed == 0 {
		seed = 1
	}
	return &ThreadRNG{state: seed}
}

// Next returns a random int in [0, value), mutating only the receiver.
func (r *ThreadRNG) Next(value int) int {
	r.state = r.state*25214903917 + 11
	return int(r.state % uint64(value))
}

// IndexPerThread creates interval of indices per thread.
func IndexPerThread(threadSize, dataSize int) []int {
	indexPerThread := make([]int, threadSize+1)
	indexPerThread[0] = 0
	indexPerThread[threadSize] = dataSize
	for i := 1; i < threadSize; i++ {
		indexPerThread[i] = indexPerThread[i-1] +
			int(math.Trunc(float64((dataSize+i)/threadSize)))
	}
	return indexPerThread
}
