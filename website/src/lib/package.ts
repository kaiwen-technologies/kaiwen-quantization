import source from "../../../src/kaiwen_quantization/__init__.py?raw";

export const pypi = "https://pypi.org/project/kaiwen-quantization/";

const match = /^__version__ = "([^"]+)"$/m.exec(source);
if (!match) throw new Error("package version not found");
export const version = match[1];
