// KDX Image Saver - the info box of the node: what went into the file and what is missing. Hidden until the user
// shows it; something missing is said in a message then.
import { app } from "../../scripts/app.js";
import { ComfyWidgets } from "../../scripts/widgets.js";
import { addInfoMenu, followInfoSetting, infoShown, setupInfo } from "./kdx_image_saver/infobox.mjs?v=0.1.0";
import { ensureTheme } from "./kdx_image_saver/theme.mjs?v=0.1.0";

const NODE = "KDX_Save_Image";
const BOX = "kdx_summary";
const box = (node) => node.widgets?.find((w) => w.name === BOX);

function addBox(node) {
  if (!box(node)) {
    const w = ComfyWidgets.STRING(node, BOX, ["STRING", { multiline: true }], app).widget;
    w.serialize = false; // not saved in the workflow, not sent to the server
    w.options = { ...(w.options || {}), serialize: false, getMinHeight: () => 100 };
    w.value = "";
    if (w.inputEl) {
      ensureTheme();
      w.inputEl.readOnly = true;
      w.inputEl.placeholder = "What was written into the file appears here after a run.";
      w.inputEl.classList.add("kdxi-root", "kdxi-summary");
    }
  }
  setupInfo(node, box);
}

let told = "";
function show(node, text) {
  const w = box(node);
  if (!w) return;
  const warnings = text.split("\n").filter((l) => l.startsWith("⚠"));
  w.value = text;
  if (w.inputEl) {
    w.inputEl.value = text;
    w.inputEl.classList.toggle("warn", warnings.length > 0);
  }
  if (warnings.length && !infoShown(node) && warnings.join() !== told) { // once, not for every image of a queue
    told = warnings.join();
    app.extensionManager?.toast?.add({ severity: "warn", summary: "KDX Save Image", detail: warnings.join("\n").replace(/⚠ /g, ""), life: 9000 });
  }
}

app.registerExtension({
  name: "KDX.ImageSaver",
  setup() { followInfoSetting(); },
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData?.name !== NODE) return;
    addInfoMenu(nodeType);
    const orig = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (message) {
      const r = orig?.apply(this, arguments);
      if (message?.kdx_summary) show(this, message.kdx_summary[0]);
      return r;
    };
  },
  nodeCreated(node) { if (node.comfyClass === NODE) addBox(node); },
  loadedGraphNode(node) { if (node.comfyClass === NODE) addBox(node); },
});
