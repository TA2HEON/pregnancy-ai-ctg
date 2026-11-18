import fs from 'node:fs/promises';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
const runtime='C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1110-778-0_26.1110.778.0_x64__3k8sg7r9htsxt/dependencies';
process.env.RUNTIME_NODE_MODULES=runtime+'/node/node_modules';
const skill='C:/Users/user/.codex/plugins/cache/openai-primary-runtime/presentations/26.1110.11258/skills/presentations';
const workspace='C:/Users/user/Documents/ChatGPT/임산부 AI';
const {finalizePresentation}=await import(pathToFileURL(skill+'/container_tools/artifact_tool_utils.mjs').href);
const tables=[4,5,6,7,8,9,10,11,12,13,14,15];
const result=await finalizePresentation({
 workspaceDir:workspace,
 candidatePath:workspace+'/.ctg-build/candidate-restored.pptx',
 finalPath:workspace+'/output/CTG_의료진협의_연구현황_TASK범위_2026.11.12.pptx',
 pythonExecutable:runtime+'/python/python.exe',
 integrityValidatorPath:skill+'/container_tools/inspect_presentation_package_integrity.py',
 layoutValidatorPath:skill+'/container_tools/inspect_presentation_layout_geometry.py',
 layoutArgs:['--expected-slide-size-emu','18288000,10287000','--validate-bullet-geometry','--validate-heading-fit',...tables.flatMap(n=>['--require-native-table-slide',String(n)])],
 explicitTotalSlideCount:16,
 requiredNativeTableOwnerSlides:tables,
 fontPolicy:{basis:'reference',families:['Gmarket Sans Bold','Gmarket Sans Medium'],referencePath:'C:/Users/user/Desktop/CTG 연구진행상황/연구진행상황_김태헌)2026.10.19.pptx',referenceSha256:'2dafed8abc49d8b72498d2d9f411d6aa8572bfb815385217bc6e9a67866aff60'},
 verifyArtifactToolImport:true,
 receiptPath:workspace+'/.ctg-build/validation.json'
});
console.log(JSON.stringify(result,null,2));
