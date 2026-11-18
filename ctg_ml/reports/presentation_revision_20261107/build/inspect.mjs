import fs from 'node:fs/promises';
import {PresentationFile,FileBlob} from 'file:///C:/Users/user/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs';
const dir='C:/Users/user/.codex/attachments/7870a0d7-ba9f-47f1-bdef-4a4fb46da1e3';
const file=(await fs.readdir(dir)).find(f=>f.endsWith('.pptx'));
const p=await PresentationFile.importPptx(await FileBlob.load(dir+'/'+file));
await fs.writeFile('source-path.txt',dir+'/'+file);
await fs.writeFile('inspect.ndjson',(await p.inspect({select:'$.slides[*]',include:['id','index','elements.id','elements.kind','elements.text','elements.position','elements.style']})).ndjson);
await fs.writeFile('layouts.ndjson',(await p.inspect({kind:'layout',maxChars:30000})).ndjson);
for(let i=0;i<p.slides.items.length;i++){
 const s=p.slides.items[i];
 await fs.writeFile(`before-${i+1}.png`,new Uint8Array(await (await p.export({slide:s,format:'png',scale:.65})).arrayBuffer()));
}
console.log('rendered',p.slides.items.length);
