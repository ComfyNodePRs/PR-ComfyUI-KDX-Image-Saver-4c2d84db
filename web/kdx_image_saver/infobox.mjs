// KDX - the info box inside a node can be shown or hidden. The same file is used by every KDX pack with such a box.
//
// Hidden by default, so the nodes stay small. Right-click the node > "Show info in the node" decides for one node
// (saved with the workflow); Settings > KDX > "Show info inside the nodes" decides for all the others.
import { app } from "../../../scripts/app.js";

const SETTING = "KDX.ShowInfo";
const EVENT = "kdx-show-info";
const PROP = "kdx_show_info";

function everywhere() {
  try { return app.extensionManager.setting.get(SETTING) === true; } catch (_e) { return false; }
}
export const infoShown = (node) => (typeof node.properties?.[PROP] === "boolean" ? node.properties[PROP] : everywhere());

function apply(node, widget) {
  const hidden = !infoShown(node);
  if (!widget._kdxInfoSize) widget._kdxInfoSize = { own: Object.hasOwn(widget, "computeSize"), fn: widget.computeSize };
  const changed = !!widget.hidden !== hidden;
  widget.hidden = hidden;
  widget.options = { ...(widget.options || {}), hidden };
  if (hidden) widget.computeSize = () => [0, -4];
  else if (widget._kdxInfoSize.own) widget.computeSize = widget._kdxInfoSize.fn;
  else delete widget.computeSize;
  if (widget.inputEl) widget.inputEl.style.display = hidden ? "none" : "";
  return changed;
}

const height = (node) => node.computeSize?.()?.[1] || 0;

/** The node grows or shrinks by the box alone, so a size chosen by the user is kept. */
function refit(node, before) {
  const least = node.computeSize?.();
  if (least && node.size) node.setSize?.([Math.max(node.size[0], least[0]), Math.max(least[1], node.size[1] + least[1] - before)]);
  node.setDirtyCanvas?.(true, true);
}

/** Call once per new node, and again after a workflow was loaded (`node.properties` are in place then). */
export function setupInfo(node, getWidget, resize = !node._kdxInfoWidget) {
  const w = getWidget(node);
  if (!w) return;
  node._kdxInfoWidget = getWidget;
  const before = height(node);
  if (apply(node, w)) refit(node, resize ? before : height(node)); // a loaded workflow brings the right size
}

/** The menu entry of a node type; call it in beforeRegisterNodeDef. */
export function addInfoMenu(nodeType) {
  const orig = nodeType.prototype.getExtraMenuOptions;
  nodeType.prototype.getExtraMenuOptions = function (_canvas, options) {
    const r = orig?.apply(this, arguments);
    const shown = infoShown(this);
    options.push({
      content: shown ? "Hide info in the node" : "Show info in the node",
      callback: () => {
        this.properties = this.properties || {};
        this.properties[PROP] = !shown;
        setupInfo(this, this._kdxInfoWidget, true);
        this.graph?.change?.();
      },
    });
    return r;
  };
}

/** Call in setup(). The first KDX pack adds the setting, all of them follow it. */
export function followInfoSetting() {
  try {
    app.ui.settings.addSetting({
      id: SETTING, category: ["KDX", "Nodes", "Show info"], name: "Show info inside the nodes", type: "boolean", defaultValue: false,
      tooltip: "What was loaded, the resulting size, the answer of the LLM. One node: right-click it.",
      onChange: () => window.dispatchEvent(new Event(EVENT)),
    });
  } catch (_e) { /* another KDX pack has added it */ }
  window.addEventListener(EVENT, () => {
    for (const n of app.graph?._nodes || app.graph?.nodes || []) if (n._kdxInfoWidget) setupInfo(n, n._kdxInfoWidget, true);
  });
}
