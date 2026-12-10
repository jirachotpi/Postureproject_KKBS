// Runs after `next build` (npm "postbuild").
// Next 16's static export writes route prefetch data as settings/__next.settings/__PAGE__.txt,
// but the browser asks for settings/__next.settings.__PAGE__.txt, which a plain static host
// (Vercel, any file server) answers with 404. This copies each file to the name the browser uses.
import { copyFileSync, existsSync, readdirSync, statSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const OUT = fileURLToPath(new URL("../out/", import.meta.url));
let copied = 0;

function walk(dir) {
    for (const name of readdirSync(dir)) {
        const path = join(dir, name);
        if (!statSync(path).isDirectory()) continue;
        if (name.startsWith("__next.")) {
            for (const file of readdirSync(path)) {
                const src = join(path, file);
                const dest = join(dir, `${name}.${file}`);
                if (statSync(src).isFile() && !existsSync(dest)) {
                    copyFileSync(src, dest);
                    copied++;
                }
            }
        } else {
            walk(path);
        }
    }
}

if (existsSync(OUT)) {
    walk(OUT);
    console.log(`flatten-prefetch: ${copied} prefetch file(s) copied`);
}
