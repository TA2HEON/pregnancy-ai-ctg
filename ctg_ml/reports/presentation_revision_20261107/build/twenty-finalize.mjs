import path from 'node:path';
import fs from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {constants} from 'node:fs';
import {finalizePresentation} from 'file:///C:/Users/user/.codex/plugins/cache/openai-primary-runtime/presentations/26.1026.10807/skills/presentations/container_tools/artifact_tool_utils.mjs';
const skill='C:/Users/user/.codex/plugins/cache/openai-primary-runtime/presentations/26.1026.10807/skills/presentations';
const source=(await fs.readFile('source-path.txt','utf8')).trim();
const final=path.resolve('../output/CTG_AI_20slides_20261108.pptx');
// Windows workspace disallows hard links. Preserve exclusive publication semantics.
const linkOriginal=fs.link;
fs.link=async (src,dst)=>{try{return await linkOriginal(src,dst);}catch(e){if(e.code!=='EPERM')throw e;return fs.copyFile(src,dst,constants.COPYFILE_EXCL);}};
const result=await finalizePresentation({
 workspaceDir:path.resolve('..'),candidatePath:path.resolve('twenty-candidate.pptx'),finalPath:final,
 pythonExecutable:'C:/Users/user/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe',
 integrityValidatorPath:skill+'/container_tools/inspect_presentation_package_integrity.py',
 layoutValidatorPath:skill+'/container_tools/inspect_presentation_layout_geometry.py',
 layoutArgs:['--expected-slide-size-emu','18288000,10287000','--validate-bullet-geometry','--validate-heading-fit','--require-native-table-slide','4','--require-native-table-slide','7','--require-native-table-slide','9','--require-native-table-slide','14','--require-native-table-slide','15','--require-native-table-slide','16','--require-native-table-slide','18'],
 requiredNativeTableOwnerSlides:[4,7,9,14,15,16,18], requiredNativeChartOwnerSlides:[2,6,9,13,14], materializeLiteralChartWorkbooks:false, nativeChartTargetApplication:"powerpoint",
 fontPolicy:{basis:'reference',families:['Gmarket Sans Bold','Gmarket Sans Medium'],referencePath:source,referenceSha256:createHash('sha256').update(await fs.readFile(source)).digest('hex')},
 verifyArtifactToolImport:true,receiptPath:path.resolve('twenty-validation.json')
});
console.log(JSON.stringify(result));










