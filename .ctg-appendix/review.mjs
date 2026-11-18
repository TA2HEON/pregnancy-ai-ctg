import fs from 'node:fs/promises';
import {pathToFileURL} from 'node:url';
process.env.RUNTIME_NODE_MODULES='C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1110-778-0_26.1110.778.0_x64__3k8sg7r9htsxt/dependencies/node/node_modules';
const skill='C:/Users/user/.codex/plugins/cache/openai-primary-runtime/presentations/26.1110.11258/skills/presentations';
const {importRuntimeModule}=await import(pathToFileURL(skill+'/container_tools/runtime_helpers.mjs').href);
const {PresentationFile,FileBlob}=await importRuntimeModule('@oai/artifact-tool');
const base='C:/Users/user/Documents/ChatGPT/임산부 AI';
const p=await PresentationFile.importPptx(await FileBlob.load(base+'/output/CTG_원본유지_의료진질문추가_2026.11.12.pptx'));
for(let i=16;i<22;i++){const png=await p.export({slide:p.slides.getItem(i),format:'png',scale:1});await fs.writeFile(base+`/.ctg-appendix/final-${i+1}.png`,new Uint8Array(await png.arrayBuffer()));}
console.log(JSON.stringify({slides:p.slides.items.length,appendixNotes:p.slides.items.slice(16).filter(s=>s.speakerNotes.text).length}));
