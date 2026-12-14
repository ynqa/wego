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

package co_test

import (
	"math"
	"testing"

	co "github.com/e-gun/wego/pkg/corpus/cooccurrence"
	"github.com/e-gun/wego/pkg/corpus/cooccurrence/encode"
)

// sequentialBuild is a known-correct sequential reference.
func sequentialBuild(idoc []int, typ co.CountType, window int) map[uint64]float64 {
	m := make(map[uint64]float64)
	for i := 0; i < len(idoc); i++ {
		for j := i + 1; j < len(idoc) && j <= i+window; j++ {
			enc := encode.EncodeBigram(uint64(idoc[i]), uint64(idoc[j]))
			switch typ {
			case co.Increment:
				m[enc] += 1
			case co.Proximity:
				diff := idoc[i] - idoc[j]
				if diff != 0 {
					m[enc] += 1.0 / math.Abs(float64(diff))
				}
			}
		}
	}
	return m
}

func compareMaps(t *testing.T, name string, want, got map[uint64]float64) {
	t.Helper()
	if len(want) != len(got) {
		t.Fatalf("%s: expected %d entries, got %d", name, len(want), len(got))
	}
	for k, wv := range want {
		gv, ok := got[k]
		if !ok {
			t.Errorf("%s: key %#x missing", name, k)
			continue
		}
		if gv != wv {
			t.Errorf("%s: key %#x: want %f, got %f", name, k, wv, gv)
		}
	}
}

func TestBuildParallelIncrement(t *testing.T) {
	idoc := []int{10, 20, 30, 40, 50, 60, 70, 80}
	window := 3

	want := sequentialBuild(idoc, co.Increment, window)

	cooc, _ := co.New(co.Increment)
	co.BuildParallel(cooc, idoc, co.Increment, window)
	got := cooc.EncodedMatrix()

	compareMaps(t, "increment", want, got)
}

func TestBuildParallelProximity(t *testing.T) {
	idoc := []int{100, 200, 50, 300, 150}
	window := 2

	want := sequentialBuild(idoc, co.Proximity, window)

	cooc, _ := co.New(co.Proximity)
	co.BuildParallel(cooc, idoc, co.Proximity, window)
	got := cooc.EncodedMatrix()

	compareMaps(t, "proximity", want, got)
}

func TestBuildParallelLargeDocument(t *testing.T) {
	// Use a document large enough to trigger multiple workers.
	n := 100_001
	idoc := make([]int, n)
	for i := range idoc {
		// Create distinct but bounded word IDs.
		idoc[i] = i % 5000
	}
	window := 5

	want := sequentialBuild(idoc, co.Increment, window)

	cooc, _ := co.New(co.Increment)
	co.BuildParallel(cooc, idoc, co.Increment, window)
	got := cooc.EncodedMatrix()

	compareMaps(t, "large increment", want, got)
}

func TestBuildParallelEmptyDocument(t *testing.T) {
	cooc, _ := co.New(co.Increment)
	co.BuildParallel(cooc, nil, co.Increment, 5)
	if got := len(cooc.EncodedMatrix()); got != 0 {
		t.Fatalf("expected 0 entries for empty doc, got %d", got)
	}
}

func TestBuildParallelSingleWord(t *testing.T) {
	cooc, _ := co.New(co.Increment)
	co.BuildParallel(cooc, []int{42}, co.Increment, 5)
	if got := len(cooc.EncodedMatrix()); got != 0 {
		t.Fatalf("expected 0 entries for single-word doc, got %d", got)
	}
}
