package ci

import (
	"list"

	"github.com/pyrlyn/ci/pipeline"
	shared "github.com/pyrlyn/ci/steps"
)

// The checks of docs/testing.md: keep the commands there and here the same.
//
// Order: formatting, clippy and the generated workflows, then the tests. A failed job stops the
// rest. A pull request starts CI once, when it is opened or marked ready for review; drafts and
// later pushes start nothing. Comment `/ci` or `run ci` on the pull request to run it for the last
// commit (ci-command.yml). GitHub does not count such a run on the pull request, so
// `manual-result` copies its result to the commit.
workflows: ci: {
	name: "ci"
	on: {
		push: branches:      ["main"]
		pull_request: types: pipeline.#PullRequestTypes
		workflow_dispatch: null
	}

	// A pull request and the manual runs on its branch share a group, so a new run replaces the old one.
	concurrency: pipeline.#Concurrency & {#push: "ref", "cancel-in-progress": "${{ github.event_name != 'push' }}"}
	permissions: contents: "read"
	env: CARGO_TERM_COLOR: "always"
	jobs: {
		workflows: pipeline.#Generated & {#stopRun: true}
		lint: {
			name:              "fmt and clippy"
			if:                pipeline.#NotDraft
			"runs-on":         "ubuntu-latest"
			"timeout-minutes": 20
			permissions:       pipeline.#StopPermissions
			steps: list.Concat([_rust, [
				{name: "Format", run: "cargo fmt --all --check"},
				for selection in _selections {
					name: "Clippy, \(selection.name)"
					run:  "cargo clippy --locked \(selection.args) --all-targets -- -D warnings"
				},
				pipeline.#StopRun,
			]])
		}
		test: {
			needs:             ["workflows", "lint"]
			"runs-on":         "ubuntu-latest"
			"timeout-minutes": 30
			steps: list.Concat([_rust, [
				for selection in _selections {
					name: "Test, \(selection.name)"
					run:  "cargo test --locked \(selection.args) --all-targets"
				},
			]])
		}
		"manual-result": pipeline.#ManualResult & {needs: ["workflows", "lint", "test"]}
	}
}

// The features of the facade that turn on one adapter or one report each.
_features: ["ollama", "ollama-cloud", "openai", "anthropic", "gemini", "account-openai", "account-anthropic"]

// Every crate with everything on, then the facade alone: without features, and with each feature
// by itself, so that a provider cannot come to depend on another one.
_selections: list.Concat([[
	{name: "all features", args: "--workspace --all-features"},
	{name: "no default features", args: "-p inference-keel --no-default-features"},
], [for feature in _features {
	name: "only \(feature)"
	args: "-p inference-keel --no-default-features --features \(feature)"
}]])

_rust: [
	shared.#Checkout & {with: "persist-credentials": false},
	shared.#MiseInstall,
	{uses: shared.#Actions.rustCache.ref, with: "save-if": "${{ github.ref == 'refs/heads/main' }}"},
]
