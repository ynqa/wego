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

package matrix_test

import (
	"testing"

	"github.com/e-gun/wego/pkg/model/modelutil/matrix"
)

func TestNewSmallMatrixSequential(t *testing.T) {
	m := matrix.New(10, 5, func(row int, vec []float64) {
		for j := range vec {
			vec[j] = float64(row*10 + j)
		}
	})

	if m.Row() != 10 || m.Col() != 5 {
		t.Fatalf("expected 10x5, got %dx%d", m.Row(), m.Col())
	}

	for i := 0; i < 10; i++ {
		row := m.Slice(i)
		for j := 0; j < 5; j++ {
			want := float64(i*10 + j)
			if row[j] != want {
				t.Errorf("row %d col %d: got %f, want %f", i, j, row[j], want)
			}
		}
	}
}

func TestNewLargeMatrixParallel(t *testing.T) {
	const rows, cols = 2000, 100 // well above parallelInitThreshold

	m := matrix.New(rows, cols, func(row int, vec []float64) {
		for j := range vec {
			vec[j] = float64(row*cols + j)
		}
	})

	if m.Row() != rows || m.Col() != cols {
		t.Fatalf("expected %dx%d, got %dx%d", rows, cols, m.Row(), m.Col())
	}

	for i := 0; i < rows; i++ {
		row := m.Slice(i)
		for j := 0; j < cols; j++ {
			want := float64(i*cols + j)
			if row[j] != want {
				t.Errorf("row %d col %d: got %f, want %f", i, j, row[j], want)
			}
		}
	}
}
