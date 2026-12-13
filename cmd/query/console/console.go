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

package console

import (
	"os"

	"github.com/pkg/errors"
	"github.com/spf13/cobra"

	"github.com/e-gun/wego/cmd/query/cmdutil"
	"github.com/e-gun/wego/pkg/embedding"
	"github.com/e-gun/wego/pkg/search"
	"github.com/e-gun/wego/pkg/search/console"
)

var (
	inputFile string
	rank      int
)

func New() *cobra.Command {
	cmd := &cobra.Command{
		Use:   "console",
		Short: "Console to investigate word vectors",
		Example: "  wego console -i example/word_vectors.txt\n" +
			"  >> apple + banana\n" +
			"  ...",
		RunE: func(cmd *cobra.Command, args []string) error {
			return execute()
		},
	}
	cmdutil.AddInputFlags(cmd, &inputFile)
	cmdutil.AddRankFlags(cmd, &rank)
	return cmd
}

func fileExists(path string) bool {
	_, err := os.Stat(path)
	return err == nil
}

func execute() error {
	if !fileExists(inputFile) {
		return errors.Errorf("Not such a file %s", inputFile)
	}
	input, err := os.Open(inputFile)
	if err != nil {
		return err
	}
	defer input.Close()
	embs, err := embedding.Load(input)
	if err != nil {
		return err
	}
	searcher, err := search.New(embs...)
	if err != nil {
		return err
	}
	cs, err := console.New(searcher, rank)
	defer func(cs *console.Console) {
		ee := cs.Close()
		if ee != nil {

		}
	}(cs)
	if err != nil {
		return err
	}

	return cs.Run()
}
