const fs = require('fs');
const path = require('path');
const zlib = require('zlib');

function readU32BE(buf, off) {
  if (off + 4 > buf.length) throw new Error(`readU32BE out of range @0x${off.toString(16)}`);
  return buf.readUInt32BE(off);
}

function readFixedCString(buf, off, len) {
  const end = Math.min(off + len, buf.length);
  let nul = end;
  for (let i = off; i < end; i++) {
    if (buf[i] === 0) { nul = i; break; }
  }
  return buf.toString('utf8', off, nul);
}

function safeJoin(baseDir, rel) {
  // Prevent path traversal (e.g. "../../evil")
  const cleaned = rel.replace(/\\/g, '/').replace(/^\/+/, '');
  const full = path.resolve(baseDir, cleaned);
  const base = path.resolve(baseDir);
  if (!full.startsWith(base + path.sep) && full !== base) {
    throw new Error(`Refusing to write outside output dir: ${rel}`);
  }
  return full;
}

function ensureDirForFile(filePath) {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
}

function unpackSgarcCmp(inputPath, outDir) {
  const input = fs.readFileSync(inputPath);

  if (input.length < 6) throw new Error('File too small to be .cmp');

  const expectedDecompSize = readU32BE(input, 0);
  const compressed = input.subarray(4);

  // Quick sanity: zlib header often starts 78 9C / 78 DA / 78 01 etc.
  if (compressed[0] !== 0x78) {
    console.warn(`Warning: compressed stream does not start with 0x78 (zlib). Got 0x${compressed[0].toString(16)}`);
  }

  const decompressed = zlib.inflateSync(compressed);

  if (expectedDecompSize !== 0 && decompressed.length !== expectedDecompSize) {
    // Not necessarily fatal, but usually matches.
    console.warn(
      `Warning: decompressed size ${decompressed.length} != header size ${expectedDecompSize}`
    );
  }

  // Parse SA01 archive
  if (decompressed.length < 12) throw new Error('Decompressed data too small for SA01 header');
  const magic = decompressed.toString('ascii', 0, 4);
  if (magic !== 'SA01') {
    throw new Error(`Bad magic in decompressed payload: expected "SA01", got "${magic}"`);
  }

  const files = readU32BE(decompressed, 4);
  const baseOff = readU32BE(decompressed, 8);

  let cursor = 12;

  // Offsets (relative, then + baseOff)
  const offsets = new Array(files);
  for (let i = 0; i < files; i++) {
    const rel = readU32BE(decompressed, cursor);
    cursor += 4;
    offsets[i] = (rel + baseOff) >>> 0;
  }

  // Sizes
  const sizes = new Array(files);
  for (let i = 0; i < files; i++) {
    sizes[i] = readU32BE(decompressed, cursor);
    cursor += 4;
  }

  // Names: FILES * 0x80
  const names = new Array(files);
  for (let i = 0; i < files; i++) {
    names[i] = readFixedCString(decompressed, cursor, 0x80);
    cursor += 0x80;
  }

  // Extract
  fs.mkdirSync(outDir, { recursive: true });

  for (let i = 0; i < files; i++) {
    const name = names[i] && names[i].length ? names[i] : `file_${i.toString().padStart(5, '0')}.bin`;
    const off = offsets[i];
    const size = sizes[i];

    if (off + size > decompressed.length) {
      throw new Error(
        `Entry ${i} out of range: "${name}" off=0x${off.toString(16)} size=0x${size.toString(16)} ` +
        `decompLen=0x${decompressed.length.toString(16)}`
      );
    }

    const outPath = safeJoin(outDir, name);
    ensureDirForFile(outPath);
    fs.writeFileSync(outPath, decompressed.subarray(off, off + size));

    // Optional progress
    // console.log(`${i + 1}/${files} ${name} (${size} bytes)`);
  }

  console.log(`OK: extracted ${files} files to ${outDir}`);
}

function main() {
  const inputPath = process.argv[2];
  const outDirArg = process.argv[3];

  if (!inputPath) {
    console.error('Usage: node unpack-sgarc-cmp.js input.sgarc.cmp [outDir]');
    process.exit(1);
  }

  const outDir = outDirArg
    ? outDirArg
    : path.join(process.cwd(), path.basename(inputPath) + '_extracted');

  unpackSgarcCmp(inputPath, outDir);
}

main();
