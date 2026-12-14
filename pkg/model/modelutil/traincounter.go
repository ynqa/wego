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

import "sync/atomic"

// TrainCounter replaces a per-word chan struct{} training signal with an
// atomic counter.  Training goroutines call Add(1) (or batch counts)
// instead of sending on a channel; the observer polls Count() until it
// reaches total.
type TrainCounter struct {
	count int64
	total int64
}

// Add adds n to the counter atomically.
func (c *TrainCounter) Add(n int64) {
	atomic.AddInt64(&c.count, n)
}

// Count returns the current count.
func (c *TrainCounter) Count() int64 {
	return atomic.LoadInt64(&c.count)
}

// SetTotal sets the total number of expected increments.
func (c *TrainCounter) SetTotal(t int64) {
	atomic.StoreInt64(&c.total, t)
}

// Done returns true if the counter has reached or exceeded its total.
func (c *TrainCounter) Done() bool {
	return atomic.LoadInt64(&c.count) >= atomic.LoadInt64(&c.total)
}
