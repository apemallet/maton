// Copy the replay data Snakemake builds (data/web) to where the site serves it.
import { cpSync, existsSync, rmSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const source = fileURLToPath(new URL('../../data/web', import.meta.url));
const target = fileURLToPath(new URL('../static/data', import.meta.url));
if (!existsSync(source)) {
  console.error('data/web is missing; build it with `just web-data`');
  process.exit(1);
}
rmSync(target, { recursive: true, force: true });
cpSync(source, target, { recursive: true });
