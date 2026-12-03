"use strict";

const { SutraClient, SutraClientError } = require("./client.js");

let nativeModule = null;
let nativeLoadError = null;

try {
  nativeModule = require("./native.js");
} catch (err) {
  nativeLoadError = err;
}

function makeMissingNativeClass(name) {
  return class {
    constructor() {
      const reason = nativeLoadError ? nativeLoadError.message : "unknown error";
      throw new Error(
        `Native SutraDB addon is unavailable for '${name}': ${reason}. ` +
          `Use SutraClient from "@samcodesai/sutradb/client" in Edge/Serverless runtimes, ` +
          `or build the native binding with "npm run build".`
      );
    }
  };
}

const SutraDB = nativeModule ? nativeModule.SutraDB : makeMissingNativeClass("SutraDB");
const Collection = nativeModule
  ? nativeModule.Collection
  : makeMissingNativeClass("Collection");
const detectSimd = nativeModule
  ? nativeModule.detectSimd
  : () => {
      throw nativeLoadError || new Error("Native SutraDB addon is unavailable");
    };

module.exports = {
  SutraDB,
  Collection,
  detectSimd,
  SutraClient,
  SutraClientError,
};
