// node tests/check_demo.js : the browser algorithms must pick exactly what the Python ones pick.
const fs = require("fs"), path = require("path"), docs = path.join(__dirname, "..", "docs");
if (typeof atob === "undefined") global.atob = s => Buffer.from(s, "base64").toString("binary");
const { unpack, linearProbe, repexp, pktp } = require(path.join(docs, "algorithms.js"));
const DEMO = JSON.parse(fs.readFileSync(path.join(docs, "demo-data.js"), "utf8")
  .replace("const DEMO = ", "").replace(/;\s*$/, ""));
let bad = 0;
for (const raw of DEMO) {
  const p = unpack(raw), ours = [linearProbe(p, 16), repexp(p, 16, raw.first), pktp(p, 16)];
  const same = ours.map((o, i) => JSON.stringify(o) === JSON.stringify(raw.orders[i]));
  console.log(raw.id, same.join(" "));
  bad += same.filter(s => !s).length;
}
process.exit(bad ? 1 : 0);
