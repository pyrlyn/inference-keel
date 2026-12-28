#!/usr/bin/env node
// Pins pyrlyn/site-generator to the exact tag in website/site.json and builds this repository.
import fs from "node:fs";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const websiteDir = path.dirname(fileURLToPath(import.meta.url));
const repoDir = path.resolve(websiteDir, "..");
const pin = JSON.parse(fs.readFileSync(path.join(websiteDir, "site.json"), "utf8"));
const version = String(pin.version || "");
if (!/^v\d+\.\d+\.\d+$/.test(version)) {
  console.error("website/site.json must pin an exact version tag such as v1.0.0");
  process.exit(1);
}
if (pin.generator && pin.generator !== "pyrlyn/site-generator") {
  console.error("website/site.json generator must be pyrlyn/site-generator");
  process.exit(1);
}

const cache = process.env.PYRLYN_SITE_GENERATOR
  ? path.resolve(process.env.PYRLYN_SITE_GENERATOR)
  : path.join(websiteDir, ".generator", version);

if (!fs.existsSync(path.join(cache, "build.mjs"))) {
  if (process.env.PYRLYN_SITE_GENERATOR) {
    console.error("PYRLYN_SITE_GENERATOR does not contain build.mjs: " + cache);
    process.exit(1);
  }
  fs.rmSync(cache, { recursive: true, force: true });
  fs.mkdirSync(path.dirname(cache), { recursive: true });
  const cloned = spawnSync("git", [
    "clone", "--depth", "1", "--branch", version,
    "https://github.com/pyrlyn/site-generator.git", cache,
  ], { stdio: "inherit" });
  if (cloned.status !== 0) process.exit(cloned.status ?? 1);
}

const built = spawnSync(process.execPath, [path.join(cache, "build.mjs")], {
  stdio: "inherit",
  env: { ...process.env, PYRLYN_SITE_ROOT: repoDir },
});
process.exit(built.status ?? 1);
