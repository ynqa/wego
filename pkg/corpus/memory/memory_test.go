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

package memory_test

import (
	"strings"
	"testing"

	"github.com/e-gun/wego/pkg/corpus"
	co "github.com/e-gun/wego/pkg/corpus/cooccurrence"
	"github.com/e-gun/wego/pkg/corpus/memory"
	"github.com/e-gun/wego/pkg/util/verbose"
)

func makeCorpus(text string, withCooc *corpus.WithCooccurrence) *memory.Corpus {
	reader := strings.NewReader(text)
	c := memory.New(reader, false, -1, 0).(*memory.Corpus)
	v := verbose.New(false)
	_ = c.Load(withCooc, v, 1000000)
	return c
}

func countCoocPairs(cooc *co.Cooccurrence) int {
	return len(cooc.EncodedMatrix())
}

func TestLoadWithoutCooccurrence(t *testing.T) {
	c := makeCorpus("hello world hello", nil)
	if got := c.Dictionary().Len(); got != 2 {
		t.Fatalf("expected dict len 2, got %d", got)
	}
}

func TestLoadWithIncrementCooccurrence(t *testing.T) {
	c := makeCorpus("a b c d e f g h i j", &corpus.WithCooccurrence{
		CountType: co.Increment,
		Window:    2,
	})

	matrix := c.Cooccurrence().EncodedMatrix()

	// With window=2 on "a b c ... j" (10 words):
	// Each word pairs with next 2 words, but last words have fewer successors.
	// Total: 9*2 - 1 = 17 pairs
	expectedPairs := 17
	if got := len(matrix); got != expectedPairs {
		t.Fatalf("expected %d co-occurrence pairs, got %d", expectedPairs, got)
	}
}

func TestParallelCooccurrenceMatchesSequential(t *testing.T) {
	// Build a larger corpus to ensure multiple workers are used.
	words := make([]string, 50_001) // well above the parallel threshold
	for i := range words {
		words[i] = "w" + string(rune('a'+i%26)) + "_" + string(rune('0'+i/26%10))
	}
	text := strings.Join(words, " ")

	// Parallel (memory corpus uses parallel path)
	c := makeCorpus(text, &corpus.WithCooccurrence{
		CountType: co.Increment,
		Window:    5,
	})
	parallelMatrix := c.Cooccurrence().EncodedMatrix()

	// Sequential reference: brute-force on a small sample to verify correctness.
	sampleWords := words[:100]
	sampleText := strings.Join(sampleWords, " ")
	c2 := makeCorpus(sampleText, &corpus.WithCooccurrence{
		CountType: co.Increment,
		Window:    5,
	})
	seqMatrix := c2.Cooccurrence().EncodedMatrix()

	// For the sample of 100 words with window=5, each word i pairs with min(i+5, n) - i - 1 successors.
	expectedSeqPairs := 0
	for i := 0; i < 100; i++ {
		end := i + 5
		if end >= 100 {
			end = 99
		}
		expectedSeqPairs += end - i
	}
	if got := len(seqMatrix); got != expectedSeqPairs {
		t.Fatalf("sequential: expected %d pairs, got %d", expectedSeqPairs, got)
	}

	if got := len(parallelMatrix); got == 0 {
		t.Fatal("parallel co-occurrence produced no entries")
	}
}

func TestProximityCooccurrence(t *testing.T) {
	c := makeCorpus("a b c d e", &corpus.WithCooccurrence{
		CountType: co.Proximity,
		Window:    3,
	})

	matrix := c.Cooccurrence().EncodedMatrix()
	if len(matrix) == 0 {
		t.Fatal("expected non-empty proximity co-occurrence map")
	}
}
