package ci

import (
	"github.com/pyrlyn/ci/pipeline"
)

workflows: "ci-command": pipeline.#CommandWorkflow
