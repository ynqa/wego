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

package modelutil_test

import (
	"sync"
	"testing"

	"github.com/e-gun/wego/pkg/model/modelutil"
)

func TestTrainCounterBasic(t *testing.T) {
	c := new(modelutil.TrainCounter)
	c.SetTotal(100)

	if c.Done() {
		t.Fatal("counter should not be done yet")
	}

	for i := 0; i < 50; i++ {
		c.Add(1)
	}
	if c.Count() != 50 {
		t.Fatalf("expected count 50, got %d", c.Count())
	}
	if c.Done() {
		t.Fatal("counter should not be done at 50/100")
	}

	c.Add(50)
	if !c.Done() {
		t.Fatal("counter should be done at 100/100")
	}
	if c.Count() != 100 {
		t.Fatalf("expected count 100, got %d", c.Count())
	}
}

func TestTrainCounterConcurrent(t *testing.T) {
	c := new(modelutil.TrainCounter)
	total := int64(10_000)
	c.SetTotal(total)

	var wg sync.WaitGroup
	workers := 8
	perWorker := total / int64(workers)

	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := int64(0); i < perWorker; i++ {
				c.Add(1)
			}
		}()
	}

	// Poll until done.
	for !c.Done() {
		// spin — real usage has time.Sleep
	}

	wg.Wait()

	if got := c.Count(); got != total {
		t.Fatalf("expected %d, got %d", total, got)
	}
}

func TestTrainCounterBatchAdd(t *testing.T) {
	c := new(modelutil.TrainCounter)
	c.SetTotal(1000)

	const batchSize = 100
	c.Add(batchSize * 5)
	if c.Count() != 500 {
		t.Fatalf("expected 500, got %d", c.Count())
	}

	c.Add(batchSize * 6)
	if !c.Done() {
		t.Fatal("should be done at 1100/1000")
	}
}
