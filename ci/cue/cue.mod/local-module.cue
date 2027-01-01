// gen.sh fetches pyrlyn/ci at the commit in `revision` into .deps.
deps: {
	"cue.dev/x/githubactions@v0": {}
	"github.com/pyrlyn/ci@v0": replaceWith: "./.deps/pyrlyn-ci"
}
