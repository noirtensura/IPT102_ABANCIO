import assert from "node:assert/strict";
import test from "node:test";
import { estimatePattern } from "../static/js/browser-vision.js";

test("the browser demo reports a score only after the color check passes", () => {
  const image = { naturalWidth: 160, naturalHeight: 160 };
  let color = [0, 0, 255, 255];
  globalThis.document = {
    createElement: () => ({
      getContext: () => ({
        drawImage() {},
        getImageData: () => {
          const data = new Uint8ClampedArray(160 * 160 * 4);
          for (let offset = 0; offset < data.length; offset += 4) data.set(color, offset);
          return { data };
        },
      }),
    }),
  };

  try {
    assert.deepEqual(estimatePattern(image), { is_human_skin: false });
    color = [191, 138, 114, 255];
    const demo = estimatePattern(image);
    assert.equal(demo.is_human_skin, true);
    assert.equal(demo.predicted_class, "healthy_skin");
    assert.ok(demo.confidence > 0 && demo.confidence <= 100);
  } finally {
    delete globalThis.document;
  }
});
