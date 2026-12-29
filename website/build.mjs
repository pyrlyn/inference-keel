#!/usr/bin/env node
// Pins pyrlyn/site-generator to the exact tag in website/site.json and builds this repository.
import fs from "node:fs";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { gunzipSync } from "node:zlib";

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

const TAR_BLOCK_SIZE = 512;
const TAR_NAME_OFFSET = 0;
const TAR_NAME_LENGTH = 100;
const TAR_SIZE_OFFSET = 124;
const TAR_SIZE_LENGTH = 12;
const TAR_TYPE_OFFSET = 156;
const TAR_PREFIX_OFFSET = 345;
const TAR_PREFIX_LENGTH = 155;
const OCTAL_RADIX = 8;
const DOWNLOAD_TIMEOUT_MS = 60_000;
const REGULAR_FILE_TYPES = new Set(["0", "\0"]);

function readTarString(block, offset, length) {
  const slice = block.subarray(offset, offset + length);
  const end = slice.indexOf(0);
  return slice.subarray(0, end === -1 ? length : end).toString("utf8");
}

// Extracts a gzip-compressed tar archive into destDir, dropping the single top-level
// directory that GitHub adds to source archives (same layout as a git clone).
function extractTarGz(archive, destDir) {
  const tar = gunzipSync(archive);
  const root = path.resolve(destDir);
  for (let offset = 0; offset + TAR_BLOCK_SIZE <= tar.length; ) {
    const header = tar.subarray(offset, offset + TAR_BLOCK_SIZE);
    if (header.every((byte) => byte === 0)) break;
    const name = readTarString(header, TAR_NAME_OFFSET, TAR_NAME_LENGTH);
    const prefix = readTarString(header, TAR_PREFIX_OFFSET, TAR_PREFIX_LENGTH);
    const fullName = prefix ? prefix + "/" + name : name;
    const size = parseInt(readTarString(header, TAR_SIZE_OFFSET, TAR_SIZE_LENGTH).trim() || "0", OCTAL_RADIX);
    const type = String.fromCharCode(header[TAR_TYPE_OFFSET]);
    const dataStart = offset + TAR_BLOCK_SIZE;
    offset = dataStart + Math.ceil(size / TAR_BLOCK_SIZE) * TAR_BLOCK_SIZE;

    const parts = fullName.split("/").filter((part) => part !== "" && part !== ".");
    if (parts.length <= 1 || parts.includes("..")) continue;
    const relative = parts.slice(1).join("/");
    const target = path.resolve(root, relative);
    if (!target.startsWith(root + path.sep)) continue;

    if (type === "5") {
      fs.mkdirSync(target, { recursive: true });
    } else if (REGULAR_FILE_TYPES.has(type)) {
      fs.mkdirSync(path.dirname(target), { recursive: true });
      fs.writeFileSync(target, tar.subarray(dataStart, dataStart + size));
    }
  }
}

async function downloadGenerator(tag, destDir) {
  const url = "https://codeload.github.com/pyrlyn/site-generator/tar.gz/refs/tags/" + tag;
  const response = await fetch(url, { signal: AbortSignal.timeout(DOWNLOAD_TIMEOUT_MS) });
  if (!response.ok) {
    throw new Error("Failed to download " + url + ": HTTP " + response.status);
  }
  const archive = Buffer.from(await response.arrayBuffer());
  const staging = destDir + ".download";
  fs.rmSync(staging, { recursive: true, force: true });
  fs.mkdirSync(staging, { recursive: true });
  extractTarGz(archive, staging);
  if (!fs.existsSync(path.join(staging, "build.mjs"))) {
    fs.rmSync(staging, { recursive: true, force: true });
    throw new Error("Downloaded pyrlyn/site-generator " + tag + " does not contain build.mjs");
  }
  fs.rmSync(destDir, { recursive: true, force: true });
  fs.renameSync(staging, destDir);
}

if (!fs.existsSync(path.join(cache, "build.mjs"))) {
  if (process.env.PYRLYN_SITE_GENERATOR) {
    console.error("PYRLYN_SITE_GENERATOR does not contain build.mjs: " + cache);
    process.exit(1);
  }
  fs.rmSync(cache, { recursive: true, force: true });
  fs.mkdirSync(path.dirname(cache), { recursive: true });
  try {
    await downloadGenerator(version, cache);
  } catch (error) {
    console.error(String(error && error.message ? error.message : error));
    process.exit(1);
  }
}

const built = spawnSync(process.execPath, [path.join(cache, "build.mjs")], {
  stdio: "inherit",
  env: { ...process.env, PYRLYN_SITE_ROOT: repoDir },
});
process.exit(built.status ?? 1);
