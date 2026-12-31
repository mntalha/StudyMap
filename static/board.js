// The board: a big zoomable canvas for ML blocks, their connections, notes, images, HTML figures and files.
// Dragging, zooming and connecting happen here in the browser (with Vue Flow, https://vueflow.dev).
// Python does the thinking: it gives the library, checks the shapes, saves the board and opens parts (see board.py).
import {
  VueFlow, useVueFlow, Handle, Position, MarkerType, Background, Controls, MiniMap, NodeResizer,
} from "studymap-flow";
import DOMPurify from "dompurify";

const EDGE_COLORS = { ok: "#34c759", bad: "#ff3b30", warn: "#ff9500", unknown: "#c7c7cc" };
const FAMILY_COLORS = {
  gray: "#d1d1d6", pink: "#ff8fab", teal: "#5ac8d8", orange: "#ffb35c", blue: "#7ab8ff",
  indigo: "#a5a3f5", yellow: "#ffd95c", green: "#7ad98f", red: "#ff8a80", purple: "#c9a7f5",
};
const MARKS = { notes: "notes", images: "image", code: "code", board: "account_tree" };
const FILE_ICONS = { pdf: "picture_as_pdf", code: "code", other: "draft" };
const OPERATORS = ["add", "concat", "identity"];
const KEEP = ["id", "type", "position", "data", "parentNode", "style", "zIndex"];
const SIZES = { note: [280, 160], frame: [620, 320], image: [340, 240], html: [560, 400], file: [250, 72] };
const MAX_UPLOAD = 200 * 1024 * 1024;
const TYPING = "input, textarea, select, [contenteditable]";
const SANDBOX = "allow-scripts allow-popups allow-forms allow-modals";
let counter = 0;

const newId = (prefix) => `${prefix}${Date.now().toString(36)}${(counter++).toString(36)}`;
const clone = (value) => JSON.parse(JSON.stringify(value));
const pick = (object, keys) =>
  Object.fromEntries(keys.filter((key) => object[key] !== undefined && object[key] !== null).map((key) => [key, object[key]]));
const px = (size) => `${size}px`;

// An HTML figure is shown from its text, so it runs sandboxed in any browser. Its links point at its own folder.
const withBase = (html, url) => {
  const base = `<base href="${url.split("?")[0].replace(/[^/]*$/, "")}" target="_blank">`;
  return /<head[^>]*>/i.test(html) ? html.replace(/<head[^>]*>/i, (head) => head + base) : base + html;
};
const MESSAGE_DOC = (text) =>
  `<body style="font:14px -apple-system,Segoe UI,sans-serif;color:#86868b;display:grid;place-items:center;height:90vh;margin:0">${text}</body>`;
// Added to a figure while you point at a part of it: the part under the mouse gets an outline, a click sends it here.
const PICK_SCRIPT = `<script>(() => {
  const style = document.createElement("style");
  style.textContent = ".sm-pick{outline:2px solid #0071e3!important;outline-offset:2px;cursor:crosshair!important}";
  document.head.appendChild(style);
  let over = null;
  document.addEventListener("mouseover", (event) => {
    over?.classList.remove("sm-pick");
    over = event.target;
    over.classList.add("sm-pick");
  }, true);
  document.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    const part = event.target;
    part.classList.remove("sm-pick");
    const path = [];
    for (let at = part; at && at !== document.body && path.length < 6; at = at.parentElement) {
      path.unshift(at.tagName.toLowerCase() + (at.id ? "#" + at.id : "") + [...at.classList].map((name) => "." + name).join(""));
    }
    parent.postMessage({ studymapPick: {
      text: (part.innerText || part.textContent || "").trim().slice(0, 300),
      html: part.outerHTML.slice(0, 1500),
      path: path.join(" > "),
    } }, "*");
  }, true);
})();<\/script>`;

export default {
  components: { VueFlow, Background, Controls, MiniMap, NodeResizer, Handle },
  props: {
    board: Object, status: Object, library: Array, media: Array, uploadUrl: String, path: String, back: Object,
  },
  emits: ["change", "select", "open", "edit", "forget", "ai", "back", "point", "toblocks", "runpicked"],
  setup() {
    const flowId = newId("board");
    return { flowId, flow: useVueFlow(flowId), Position, MARKS, FILE_ICONS, SANDBOX };
  },
  data() {
    const board = this.board || {};
    return {
      startNodes: (board.nodes || []).map(clone),
      startEdges: (board.edges || []).map(clone),
      state: this.status || { nodes: {}, edges: {} },
      items: this.library || [],
      mediaFiles: this.media || [],
      zoom: 1,
      tab: "library",
      query: "",
      showPanel: !(board.nodes || []).length && window.innerWidth > 700, // open on an empty board
      full: false,
      live: null, // the HTML figure you are using right now gets the mouse
      picking: null, // the HTML figure you are pointing into: a click picks a part of it to change
      steps: null, // the blocks in the order the data goes through them, while playing it step by step
      step: 0,
      dropAt: null,
      uploading: 0,
      nudge: 0,
      fitted: false,
      shown: false,
      rev: 0, // changes from Python (the AI) count up; older changes from here are ignored there
      docs: {}, // HTML figures by url
      flash: [], // ids of things that just arrived
      aiOpen: false,
      hand: false, // the hand tool: dragging the board moves it, instead of drawing a selection box
      spaceHeld: false, // holding Space moves the board too, for a moment
    };
  },
  computed: {
    specs() {
      return Object.fromEntries(this.items.filter((item) => item.id.startsWith("layer:")).map((item) => [item.kind, item]));
    },
    groups() {
      const words = this.query.toLowerCase().trim();
      const groups = [];
      for (const item of this.items) {
        if (words && !`${item.caption} ${item.hint} ${item.category}`.toLowerCase().includes(words)) continue;
        let group = groups.find((g) => g.name === item.category);
        if (!group) groups.push((group = { name: item.category, items: [] }));
        group.items.push(item);
      }
      return groups;
    },
    files() {
      const words = this.query.toLowerCase().trim();
      return this.mediaFiles.filter((file) => !words || file.name.toLowerCase().includes(words));
    },
    templates() {
      return this.items.filter((item) => item.template && item.id.startsWith("template:"));
    },
    empty() {
      return this.flow.nodes.value.length === 0;
    },
    problems() {
      const ids = new Set(this.flow.nodes.value.map((node) => node.id));
      return Object.keys(this.state.nodes || {}).filter((id) => ids.has(id) && this.state.nodes[id].error);
    },
    fits() {
      return Object.values(this.state.edges || {}).some((edge) => edge.state === "ok");
    },
    pickedLayers() {
      return this.flow.getSelectedNodes.value.filter((node) => node.type === "layer");
    },
    panning() {
      return this.hand || this.spaceHeld;
    },
    isMac() {
      return /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent);
    },
    zoomClass() {
      // far away: names and output shapes, drawn bigger so they stay readable; close up: every detail
      if (this.zoom < 0.22) return "zoom-far zoom-tiny";
      if (this.zoom < 0.5) return "zoom-far";
      return this.zoom > 1.35 ? "zoom-near" : "";
    },
    boardStyle() {
      return { "--inv": Math.min(1.35, Math.max(1, 1 / this.zoom)).toFixed(3) };
    },
    stepId() {
      return this.steps ? this.steps[this.step] : null;
    },
    stepView() {
      // what the step card shows: the block, what goes in and comes out, what it does, and its note
      const node = this.stepId && this.flow.findNode(this.stepId);
      if (!node) return null;
      const info = this.info(node);
      return { node, spec: this.spec(node), info, inside: (info.marks || []).includes("board") };
    },
  },
  mounted() {
    this.pending = new Set(); // HTML figures being loaded
    this.paint();
    setTimeout(() => (this.shown = true), 1500); // never stay hidden
    this.onKey = (event) => {
      if (event.key === "Escape") {
        this.full = false;
        this.live = null;
        this.picking = null;
        if (this.steps) this.stopSteps();
      } else if (this.steps && !event.target.closest(TYPING) && ["ArrowRight", "ArrowLeft"].includes(event.key)) {
        event.preventDefault();
        this.moveStep(event.key === "ArrowRight" ? 1 : -1);
      } else if (event.code === "Space" && !event.target.closest(`${TYPING}, button`) && this.$el.contains(event.target)) {
        event.preventDefault(); // held down: drag to move the board
        this.spaceHeld = true;
      }
    };
    this.onKeyUp = (event) => {
      if (event.code === "Space") this.spaceHeld = false;
    };
    this.onBlur = () => (this.spaceHeld = false);
    this.onPaste = (event) => this.pasted(event);
    this.onHide = () => {
      if (document.visibilityState === "hidden") {
        this.flush();
        this.saveView();
      }
    };
    this.onMessage = (event) => this.picked(event);
    window.addEventListener("keydown", this.onKey);
    window.addEventListener("keyup", this.onKeyUp);
    window.addEventListener("blur", this.onBlur);
    window.addEventListener("message", this.onMessage);
    document.addEventListener("paste", this.onPaste);
    document.addEventListener("visibilitychange", this.onHide);
  },
  unmounted() {
    window.removeEventListener("keydown", this.onKey);
    window.removeEventListener("keyup", this.onKeyUp);
    window.removeEventListener("blur", this.onBlur);
    window.removeEventListener("message", this.onMessage);
    document.removeEventListener("paste", this.onPaste);
    document.removeEventListener("visibilitychange", this.onHide);
  },
  methods: {
    // ---------- how things look ----------
    spec(node) {
      return this.specs[node.data.kind] || this.specs.custom || { caption: "Layer", icon: "widgets", color: "gray", hint: "" };
    },
    info(node) {
      return (this.state.nodes || {})[node.id] || {};
    },
    isOperator(node) {
      return OPERATORS.includes(node.data.kind);
    },
    layerClass(node) {
      const info = this.info(node);
      return ["fl-c-" + this.spec(node).color, {
        "fl-bad": info.error, "fl-warn": !info.error && info.warning, "fl-good": info.shape && !info.error && !info.warning,
        "fl-flash": this.flash.includes(node.id), "fl-step-on": this.stepId === node.id, "fl-ran": info.ran,
      }];
    },
    paramText(node) {
      return Object.entries(node.data.params || {})
        .filter(([, value]) => value !== "" && value !== "auto")
        .map(([name, value]) => `${name.replace(/_/g, " ")} ${value}`)
        .join(" · ");
    },
    sameWords(a, b) {
      const plain = (text) => String(text || "").toLowerCase().replace(/[^a-z0-9]+/g, "");
      return plain(a) === plain(b) || plain(b).includes(plain(a));
    },
    onImage(node) {
      // a frame drawn on an image names a part of it: its name sits inside, small
      const graphNode = this.flow.findNode(node.id);
      const parent = graphNode && graphNode.parentNode && this.flow.findNode(graphNode.parentNode);
      return Boolean(parent && parent.type === "image");
    },
    safe(html) {
      return DOMPurify.sanitize(html || "");
    },
    htmlDoc(url) {
      if (this.docs[url] === undefined && !this.pending.has(url)) {
        this.pending.add(url);
        fetch(url, { cache: "no-cache" })
          .then((response) => (response.ok ? response.text() : Promise.reject(response.status)))
          .then((text) => (this.docs[url] = withBase(text, url)))
          .catch(() => (this.docs[url] = MESSAGE_DOC("This figure could not be loaded.")));
      }
      return this.docs[url] ?? MESSAGE_DOC("Loading…");
    },
    miniColor(node) {
      if (node.type === "layer") return FAMILY_COLORS[this.spec(node).color] || "#d1d1d6";
      if (node.type === "note") return "#ffe58f";
      if (node.type === "frame") return "rgba(0, 113, 227, 0.12)";
      return "#e5e5ea";
    },
    paint() {
      // color every connection by what Python found: green fits, red doesn't, orange is a warning
      for (const edge of this.flow.getEdges.value) {
        const info = (this.state.edges || {})[edge.id] || { state: "unknown", label: "" };
        const color = EDGE_COLORS[info.state] || EDGE_COLORS.unknown;
        const into = this.stepId !== null && edge.target === this.stepId; // the data arriving at the step shown
        edge.class = `fl-edge-${info.state}${into ? " fl-step-edge" : ""}`; // shape labels show close, or where wrong
        edge.animated = into;
        edge.style = { stroke: color, strokeWidth: 2, strokeDasharray: info.state === "bad" ? "6 5" : undefined };
        edge.markerEnd = { type: MarkerType.ArrowClosed, color, width: 16, height: 16 };
        edge.label = info.state === "bad" ? `${info.label} ✕` : info.label;
        edge.labelStyle = { fill: info.state === "ok" ? "#6e6e73" : color, fontSize: "11px", fontWeight: 500 };
        edge.labelBgStyle = { fill: "#ffffff", fillOpacity: 0.94 };
        edge.labelBgPadding = [6, 3];
        edge.labelBgBorderRadius = 7;
      }
    },

    // ---------- telling Python what happened ----------
    changed(changes) {
      if (Array.isArray(changes) && changes.every((change) =>
        change.type === "select" || (change.type === "dimensions" && change.resizing === undefined))) return;
      clearTimeout(this.timer);
      this.timer = setTimeout(() => this.flush(), 350);
    },
    flush() {
      // send unsaved changes right away (before opening a part, or when the tab is hidden)
      if (!this.timer) return;
      clearTimeout(this.timer);
      this.timer = null;
      this.$emit("change", this.snapshot());
    },
    snapshot() {
      const flow = this.flow.toObject();
      return {
        nodes: flow.nodes.map((node) => clone(pick(node, KEEP))),
        edges: flow.edges.map((edge) => pick(edge, ["id", "source", "target", "sourceHandle", "targetHandle"])),
        rev: this.rev,
      };
    },
    tell(id) {
      this.flush();
      this.$emit("select", id);
    },
    ready() {
      this.paint();
    },
    initialized() {
      // the first view: where you were last time, else everything; wait until Vue Flow has placed the nodes
      if (this.fitted) return;
      this.fitted = true;
      this.$nextTick(() => requestAnimationFrame(() => {
        if (!this.restoreView()) this.flow.fitView({ padding: 0.18, maxZoom: 1 });
        this.shown = true;
        this.returnTo();
      }));
    },
    fit() {
      this.flow.fitView({ padding: 0.15, maxZoom: 1.2, duration: 400 });
    },
    moved(event) {
      this.zoom = event.flowTransform.zoom;
    },
    connect(connection) {
      this.flow.addEdges([{ ...connection, id: newId("e") }]);
      this.$nextTick(() => this.paint());
      this.changed();
    },
    clicked(event) {
      this.tell(event.node.id);
    },
    edgeClicked(event) {
      this.tell(event.edge.id);
    },
    doubleClicked(event) {
      const node = event.node;
      if (node.type === "layer" || node.type === "frame") {
        this.remember(node.id);
        this.flush();
        this.$emit("open", node.id);
      } else if (node.type === "note") {
        this.flush();
        this.$emit("edit", node.id);
      } else if (node.type === "html") {
        this.live = node.id;
      } else {
        window.open(node.data.url, "_blank", "noopener");
      }
    },
    paneClicked() {
      this.live = null;
      this.tell(null);
    },
    grabFocus(event) {
      // keep keyboard shortcuts (delete, copy, paste) working after a click on the board
      if (!event.target.closest(`${TYPING}, button, .sm-inspector-slot, .sm-panel`)) this.$el.focus({ preventScroll: true });
    },

    // ---------- going back, and coming back to where you were ----------
    saveView() {
      if (!this.path || !this.fitted) return;
      sessionStorage.setItem(`studymap-view:${this.path}`, JSON.stringify(this.flow.getViewport()));
    },
    restoreView() {
      const saved = JSON.parse(sessionStorage.getItem(`studymap-view:${this.path}`) || "null");
      if (!saved || !Number.isFinite(saved.zoom)) return false;
      this.flow.setViewport(saved);
      this.zoom = saved.zoom;
      return true;
    },
    remember(id) {
      this.saveView();
      sessionStorage.setItem(`studymap-from:${this.path}`, id);
    },
    returnTo() {
      // back from a block's own part: that block is selected again
      const key = `studymap-from:${this.path}`;
      const id = sessionStorage.getItem(key);
      sessionStorage.removeItem(key);
      const node = id && this.flow.findNode(id);
      if (!node) return;
      this.flow.removeSelectedElements();
      this.flow.addSelectedNodes([node]);
      this.glow([id]);
      this.tell(id);
    },
    goBack() {
      this.flush();
      this.saveView();
      this.$emit("back");
    },

    // ---------- frames carry what is inside them, and images carry the frames drawn on them ----------
    within(node, ancestorId) {
      for (let parent = node.parentNode; parent; parent = (this.flow.findNode(parent) || {}).parentNode) {
        if (parent === ancestorId) return true;
      }
      return false;
    },
    dragStopped(event) {
      const all = this.flow.getNodes.value;
      for (const node of event.nodes) {
        // a block goes into the frame it is dropped in; a frame dropped on an image names a part of that image
        const hosts = all.filter((other) => other.id !== node.id && !this.within(other, node.id) &&
          (node.type === "frame" ? other.type === "image" : other.type === "frame"));
        const x = node.computedPosition.x;
        const y = node.computedPosition.y;
        const cx = x + node.dimensions.width / 2;
        const cy = y + node.dimensions.height / 2;
        const host = hosts
          .filter((h) => cx > h.computedPosition.x && cx < h.computedPosition.x + h.dimensions.width &&
                         cy > h.computedPosition.y && cy < h.computedPosition.y + h.dimensions.height)
          .sort((a, b) => a.dimensions.width * a.dimensions.height - b.dimensions.width * b.dimensions.height)[0];
        const parent = host ? host.id : undefined;
        if (parent === node.parentNode) continue;
        const origin = host ? host.computedPosition : { x: 0, y: 0 };
        this.flow.updateNode(node.id, { parentNode: parent, position: { x: x - origin.x, y: y - origin.y } });
      }
      this.changed();
    },
    release(host) {
      // what is inside a removed frame or image stays where it is
      for (const child of this.flow.getNodes.value.filter((node) => node.parentNode === host.id)) {
        this.flow.updateNode(child.id, { parentNode: undefined, position: { x: child.computedPosition.x, y: child.computedPosition.y } });
      }
    },

    // ---------- adding things ----------
    middle() {
      const box = this.$el.getBoundingClientRect();
      const at = this.flow.screenToFlowCoordinate({ x: box.left + box.width / 2, y: box.top + box.height / 2 });
      this.nudge = (this.nudge + 1) % 6; // so things added one after another don't hide each other
      return { x: at.x - 110 + this.nudge * 24, y: at.y - 60 + this.nudge * 24 };
    },
    place(item, at, announce = true, chain = false) {
      let nodes = [];
      let edges = [];
      if (item.template) {
        const ids = Object.fromEntries(item.template.nodes.map((node) => [node.id, newId("n")]));
        const byId = Object.fromEntries(item.template.nodes.map((node) => [node.id, node]));
        const depth = (node) => (node.parentNode && byId[node.parentNode] ? depth(byId[node.parentNode]) + 1 : 0);
        nodes = [...item.template.nodes].sort((a, b) => depth(a) - depth(b)).map((node) => {
          const copy = clone(node);
          copy.id = ids[node.id];
          if (node.parentNode && ids[node.parentNode]) copy.parentNode = ids[node.parentNode];
          else {
            delete copy.parentNode;
            copy.position = { x: at.x + node.position.x, y: at.y + node.position.y };
          }
          return copy;
        });
        edges = item.template.edges.filter((edge) => ids[edge.source] && ids[edge.target])
          .map((edge) => ({ id: newId("e"), source: ids[edge.source], target: ids[edge.target] }));
      } else if (item.media) { // a file (it has a `kind` too, so this comes before layers)
        const [width, height] = SIZES[item.media] || SIZES.file;
        const behind = item.media === "image" ? { zIndex: -2 } : {}; // frames drawn on an image stay on top of it
        nodes = [{ id: newId("n"), type: item.media, position: at, ...behind, style: { width: px(width), height: px(height) }, data: { url: item.url, name: item.name, kind: item.kind || "" } }];
      } else if (item.kind) {
        // a layer added while one block is selected comes after it, connected: add blocks one after another
        const selected = chain ? this.flow.getSelectedNodes.value : [];
        const after = selected.length === 1 && selected[0].type === "layer" && item.inputs !== "none" ? selected[0] : null;
        const where = after && !at ? { x: after.computedPosition.x + 320, y: after.computedPosition.y } : at || this.middle();
        nodes = [{ id: newId("n"), type: "layer", position: where, data: { kind: item.kind, name: item.caption, params: clone(item.params || {}) } }];
        if (after) edges = [{ id: newId("e"), source: after.id, target: nodes[0].id }];
        if (after && !at) setTimeout(() => this.showPair(after.computedPosition.x, where), 150);
      } else if (item.note) {
        nodes = [{ id: newId("n"), type: "note", position: at, style: { width: px(SIZES.note[0]) }, data: { text: "", html: "", color: "yellow" } }];
      } else if (item.frame) {
        nodes = [{ id: newId("n"), type: "frame", position: at, zIndex: -1, style: { width: px(SIZES.frame[0]), height: px(SIZES.frame[1]) }, data: { name: "Frame", repeat: "" } }];
      }
      if (!nodes.length) return;
      this.flow.addNodes(nodes);
      if (edges.length) this.flow.addEdges(edges);
      this.flow.removeSelectedElements();
      this.flow.addSelectedNodes(nodes.map((node) => this.flow.findNode(node.id)).filter(Boolean));
      this.$nextTick(() => this.paint());
      this.changed();
      if (announce) this.tell(nodes.length === 1 ? nodes[0].id : null);
    },
    add(item) {
      this.place(item, item.kind && !item.template ? null : this.middle(), true, true);
      if (window.innerWidth <= 700) this.showPanel = false; // on a phone, show the board again
    },
    showPair(fromX, to) {
      // a block just added after another: show both, in the room between the panels on the left and right
      const box = this.$el.getBoundingClientRect();
      const shown = (selector) => {
        const element = this.$el.querySelector(selector);
        return element && element.offsetParent ? element.getBoundingClientRect() : null;
      };
      const panel = shown(".sm-panel");
      const inspector = shown(".sm-inspector");
      const left = panel ? panel.right - box.left : 0;
      const right = inspector ? box.right - inspector.left : 0;
      const width = to.x + 220 - fromX;
      const zoom = Math.min(this.zoom || 1, Math.max(0.4, (box.width - left - right) / (width + 120)));
      const middle = (fromX + to.x + 220) / 2;
      this.flow.setCenter(middle - (left - right) / 2 / zoom, to.y + 60, { zoom, duration: 350 });
    },
    drag(event, item) {
      event.dataTransfer.setData("application/studymap", JSON.stringify(item));
      event.dataTransfer.effectAllowed = "copy";
    },
    dragOver(event) {
      if (event.dataTransfer) event.dataTransfer.dropEffect = "copy";
    },
    drop(event) {
      const at = this.flow.screenToFlowCoordinate({ x: event.clientX, y: event.clientY });
      const text = event.dataTransfer && event.dataTransfer.getData("application/studymap");
      if (text) this.place(JSON.parse(text), { x: at.x - 100, y: at.y - 40 }, true, true);
      else if (event.dataTransfer && event.dataTransfer.files.length) this.upload(event.dataTransfer.files, at);
    },
    imageLoaded(node, event) {
      // the first time an image shows, fit the box to the image's shape
      const image = event.target;
      const graphNode = this.flow.findNode(node.id);
      if (node.data.fitted || !graphNode || !image.naturalWidth) return;
      const width = parseFloat((graphNode.style || {}).width) || SIZES.image[0];
      const height = Math.round(width * image.naturalHeight / image.naturalWidth) + 28;
      this.flow.updateNode(node.id, { style: { ...graphNode.style, height: px(height) } });
      this.flow.updateNodeData(node.id, { fitted: true });
      this.changed();
    },

    // ---------- files from your computer: drop, paste or pick them ----------
    pickFiles() {
      this.$refs.picker.click();
    },
    picked(event) {
      this.upload(event.target.files, this.middle());
      event.target.value = "";
    },
    async upload(files, at) {
      const list = Array.from(files).filter((file) => file.size <= MAX_UPLOAD);
      if (!list.length || !this.uploadUrl) return;
      this.dropAt = at;
      const form = new FormData();
      for (const file of list) form.append("files", file, file.name || "pasted.png");
      this.uploading += 1;
      try {
        await fetch(this.uploadUrl, { method: "POST", body: form });
      } finally {
        this.uploading -= 1;
      }
    },

    // ---------- keyboard: delete, copy, paste, duplicate (works between boards too) ----------
    keydown(event) {
      if (event.target.closest(TYPING)) return;
      const command = event.ctrlKey || event.metaKey;
      if (command && event.key === "c") this.copy();
      else if (command && event.key === "d") {
        event.preventDefault();
        if (this.copy()) this.pasteNodes(true);
      } else if (event.key === "Delete" || event.key === "Backspace") {
        event.preventDefault();
        this.deleteSelected();
      }
    },
    pasted(event) {
      if (!this.$el.contains(document.activeElement) || (event.target.closest && event.target.closest(TYPING))) return;
      const files = event.clipboardData && event.clipboardData.files;
      if (files && files.length) {
        event.preventDefault();
        this.upload(files, this.middle());
      } else this.pasteNodes(false);
    },
    copy() {
      const selected = this.flow.getSelectedNodes.value;
      if (!selected.length) return false;
      const ids = new Set(selected.map((node) => node.id));
      let grew = true;
      while (grew) { // a selected frame or image takes what is inside it along
        grew = false;
        for (const node of this.flow.getNodes.value) {
          if (node.parentNode && ids.has(node.parentNode) && !ids.has(node.id)) grew = Boolean(ids.add(node.id));
        }
      }
      const nodes = this.flow.getNodes.value.filter((node) => ids.has(node.id)).map((node) => {
        const copy = clone(pick(node, KEEP));
        if (copy.parentNode && !ids.has(copy.parentNode)) {
          delete copy.parentNode;
          copy.position = { x: node.computedPosition.x, y: node.computedPosition.y };
        }
        return copy;
      });
      const edges = this.flow.getEdges.value.filter((edge) => ids.has(edge.source) && ids.has(edge.target))
        .map((edge) => pick(edge, ["id", "source", "target"]));
      localStorage.setItem("studymap-clipboard", JSON.stringify({ nodes, edges }));
      return true;
    },
    pasteNodes(nextToOriginal) {
      const text = localStorage.getItem("studymap-clipboard");
      if (!text) return;
      const { nodes, edges } = JSON.parse(text);
      const tops = nodes.filter((node) => !node.parentNode);
      if (!tops.length) return;
      const left = Math.min(...tops.map((node) => node.position.x));
      const top = Math.min(...tops.map((node) => node.position.y));
      const moved = nodes.map((node) => (node.parentNode ? node : { ...node, position: { x: node.position.x - left, y: node.position.y - top } }));
      this.place({ template: { nodes: moved, edges } }, nextToOriginal ? { x: left + 40, y: top + 40 } : this.middle());
    },
    deleteSelected() {
      const nodes = this.flow.getSelectedNodes.value.map((node) => node.id);
      const edges = this.flow.getSelectedEdges.value.map((edge) => edge.id);
      if (!nodes.length && !edges.length) return;
      if (edges.length) this.flow.removeEdges(edges);
      for (const id of nodes) this.removeNode(id, false);
      this.changed();
      this.tell(null);
    },
    showProblem() {
      const id = this.problems[0];
      if (id) this.focusNode(id);
    },
    toggleAi() {
      this.aiOpen = !this.aiOpen;
      this.$emit("ai", this.aiOpen);
      if (this.aiOpen) this.$el.scrollIntoView({ block: "nearest", behavior: "smooth" }); // on phones the chat is a sheet at its bottom
    },

    // ---------- playing the data through the board, block by block ----------
    flowOrder() {
      // the blocks in the order the data reaches them (left to right among equals); blocks in a loop are left out
      const blocks = this.flow.getNodes.value.filter((node) => node.type === "layer");
      const ids = new Set(blocks.map((node) => node.id));
      const edges = this.flow.getEdges.value.filter((edge) => ids.has(edge.source) && ids.has(edge.target));
      const waiting = Object.fromEntries(blocks.map((node) => [node.id, 0]));
      for (const edge of edges) waiting[edge.target] += 1;
      const byPlace = (a, b) => a.computedPosition.x - b.computedPosition.x || a.computedPosition.y - b.computedPosition.y;
      const ready = blocks.filter((node) => !waiting[node.id]).sort(byPlace);
      const order = [];
      while (ready.length) {
        const node = ready.shift();
        order.push(node.id);
        for (const edge of edges.filter((item) => item.source === node.id)) {
          if (--waiting[edge.target] === 0) ready.push(this.flow.findNode(edge.target));
        }
        ready.sort(byPlace);
      }
      return order;
    },
    toggleSteps() {
      if (this.steps) return this.stopSteps();
      const order = this.flowOrder();
      if (!order.length) return;
      this.live = this.picking = null;
      this.steps = order;
      this.step = 0;
      this.showStep();
    },
    moveStep(by) {
      this.step = Math.max(0, Math.min(this.steps.length - 1, this.step + by));
      this.showStep();
    },
    showStep() {
      this.paint();
      const node = this.flow.findNode(this.stepId);
      if (!node) return;
      const zoom = Math.max(0.9, Math.min(this.zoom, 1.3));
      this.flow.setCenter(node.computedPosition.x + node.dimensions.width / 2,
                          node.computedPosition.y + node.dimensions.height / 2 + 90 / zoom, { zoom, duration: 500 });
    },
    stopSteps() {
      this.steps = null;
      this.step = 0;
      this.paint();
    },
    openStep() {
      const id = this.stepId;
      this.stopSteps();
      this.$emit("open", id);
    },

    // ---------- pointing at a part of an HTML figure, to change it ----------
    pickIn(node) {
      this.live = null;
      this.picking = this.picking === node.id ? null : node.id;
    },
    figureDoc(node) {
      const doc = this.htmlDoc(node.data.url);
      return this.picking === node.id ? doc + PICK_SCRIPT : doc;
    },
    picked(event) {
      const part = event.data && event.data.studymapPick;
      if (!part || !this.picking) return;
      const frame = [...this.$el.querySelectorAll(".fl-html iframe")].find((item) => item.contentWindow === event.source);
      const node = frame && this.flow.findNode(frame.dataset.node);
      if (!node) return;
      this.picking = null;
      this.$emit("point", { node: node.id, name: node.data.name, url: node.data.url, ...part });
    },

    // ---------- called from Python ----------
    setStatus(status) {
      this.state = status;
      this.paint();
    },
    setBoard(board, rev, status) {
      // the AI changed the board: show its version (what is open in the inspector stays)
      this.rev = rev;
      if (status) this.state = status;
      clearTimeout(this.timer);
      this.timer = null;
      this.flow.setNodes((board.nodes || []).map(clone));
      this.flow.setEdges((board.edges || []).map(clone));
      this.$nextTick(() => this.paint());
    },
    highlight(ids) {
      const found = ids.filter((id) => this.flow.findNode(id));
      if (!found.length) return;
      this.glow(found);
      this.flow.fitView({ nodes: found, padding: 0.6, maxZoom: 1, duration: 600 });
    },
    glow(ids) {
      this.flash = ids;
      clearTimeout(this.flashTimer);
      this.flashTimer = setTimeout(() => (this.flash = []), 2600);
    },
    selectedIds() {
      return this.pickedLayers.map((node) => node.id);
    },
    runPicked() {
      this.flush();
      this.$emit("runpicked", this.selectedIds());
    },
    clearPicked() {
      this.flow.removeSelectedElements();
      this.tell(null);
    },
    setAiOpen(open) {
      this.aiOpen = open;
    },
    setLibrary(items) {
      this.items = items;
    },
    setMedia(media) {
      this.mediaFiles = media;
    },
    updateNode(id, data) {
      this.flow.updateNodeData(id, data);
      this.changed();
    },
    removeNode(id, announce = true) {
      const node = this.flow.findNode(id);
      if (!node) return;
      this.release(node);
      this.flow.removeNodes([id]);
      this.changed();
      if (announce) this.tell(null);
    },
    removeEdge(id) {
      this.flow.removeEdges([id]);
      this.changed();
      this.tell(null);
    },
    focusNode(id) {
      const node = this.flow.findNode(id);
      if (!node) return;
      this.flow.removeSelectedElements();
      this.flow.addSelectedNodes([node]);
      const zoom = 1.1;
      const roomForPanel = this.$el.clientWidth > 700 ? 170 / zoom : 0; // keep it clear of the panel on the right
      this.flow.setCenter(node.computedPosition.x + node.dimensions.width / 2 + roomForPanel,
                          node.computedPosition.y + node.dimensions.height / 2, { zoom, duration: 500 });
      this.tell(id);
    },
    unselect() {
      this.flow.removeSelectedElements();
    },
    placeFiles(files) {
      const at = this.dropAt || this.middle();
      this.dropAt = null;
      files.forEach((file, n) => this.place(file, { x: at.x + n * 36, y: at.y + n * 36 }, files.length === 1));
    },
  },
  template: `
    <div class="sm-board" :class="[zoomClass, { 'sm-shown': shown, 'sm-board-full': full, 'sm-ai-open': aiOpen, 'sm-stepping': steps, 'sm-panning': panning }]"
         :style="boardStyle" tabindex="0"
         @keydown="keydown" @pointerdown.capture="grabFocus" @dragover.prevent="dragOver" @drop.prevent="drop">
      <VueFlow :id="flowId" :nodes="startNodes" :edges="startEdges" :min-zoom="0.06" :max-zoom="3"
               :snap-to-grid="true" :snap-grid="[10, 10]" :delete-key-code="null" :zoom-on-double-click="false"
               :connection-radius="40" :elevate-nodes-on-select="false"
               :selection-key-code="panning ? null : true" :pan-on-drag="panning ? true : [1, 2]"
               :pan-activation-key-code="null" selection-mode="partial"
               @nodes-change="changed" @edges-change="changed" @connect="connect" @move="moved" @move-end="saveView"
               @pane-ready="ready" @nodes-initialized="initialized" @node-drag-stop="dragStopped" @node-click="clicked"
               @edge-click="edgeClicked" @node-double-click="doubleClicked" @pane-click="paneClicked">
        <Background :gap="24" :size="1.3" pattern-color="#d4d4da" />
        <MiniMap v-if="!empty" pannable zoomable :node-color="miniColor" :node-border-radius="6" mask-color="rgba(240, 240, 245, 0.7)" />
        <Controls position="bottom-left" :show-interactive="false" :show-fit-view="false" />

        <template #node-layer="node">
          <div class="fl-wrap" :title="info(node).error || ''">
            <Handle type="target" :position="Position.Left" :class="{ 'fl-closed': spec(node).inputs === 'none' }" />
            <div v-if="isOperator(node)" class="fl-op" :class="layerClass(node)">
              <span class="material-symbols-rounded">{{ spec(node).icon }}</span>
              <span v-if="info(node).error" class="material-symbols-rounded fl-op-flag">flag</span>
            </div>
            <div v-else class="fl-layer" :class="layerClass(node)">
              <div class="fl-caption">
                <span class="material-symbols-rounded fl-icon">{{ spec(node).icon }}</span>
                <span v-if="!sameWords(spec(node).caption, node.data.name)" class="fl-caption-text">{{ spec(node).caption }}</span>
                <span v-if="info(node).error" class="material-symbols-rounded fl-flag">flag</span>
                <span v-else-if="info(node).shape && !info(node).warning" class="material-symbols-rounded fl-tick">check_circle</span>
              </div>
              <div class="fl-name">{{ node.data.name }}</div>
              <div v-if="(info(node).facts || []).length" class="fl-facts">
                <span v-for="fact in info(node).facts" :key="fact" class="fl-fact">{{ fact }}</span>
              </div>
              <div v-if="info(node).sample" class="fl-sample" :title="'The sample that goes in: ' + info(node).sample.text">
                <img v-if="info(node).sample.img" :src="info(node).sample.img" draggable="false" alt="" />
                <span v-else>{{ info(node).sample.text }}</span>
              </div>
              <div class="fl-hint">{{ spec(node).hint }}</div>
              <div v-if="paramText(node) && !(info(node).facts || []).length" class="fl-params">{{ paramText(node) }}</div>
              <div v-if="!(info(node).run && !info(node).run.error) && ((info(node).shape && info(node).shape !== 'text') || (info(node).inputs || []).length)" class="fl-io">
                <div v-for="(shape, n) in info(node).inputs || []" :key="'in' + n" class="fl-io-row fl-io-in">
                  <span class="fl-io-key">in</span><span class="fl-io-val">{{ shape }}</span>
                </div>
                <div class="fl-io-row fl-io-out">
                  <span class="fl-io-key">out</span><span class="fl-io-val">{{ info(node).shape || "?" }}</span>
                </div>
              </div>
              <div v-if="info(node).error" class="fl-problem">{{ info(node).error }}</div>
              <div v-else-if="info(node).warning" class="fl-problem fl-warning">{{ info(node).warning }}</div>
              <div v-if="info(node).run" class="fl-run" :class="{ 'fl-run-bad': info(node).run.error, 'fl-run-grad': info(node).run.grad, 'fl-run-old': info(node).run.old }"
                   :title="info(node).run.error || (info(node).run.grad ? 'Run ' + info(node).run.name + ': the gradient, how the loss changes with what came out' : 'Run ' + info(node).run.name + ': what came out of this block') + (info(node).run.old ? ' (an earlier run: the newest one ran only the selected blocks)' : '')">
                <div class="fl-run-top">
                  <span class="material-symbols-rounded">play_circle</span>
                  <span class="fl-run-name">Run {{ info(node).run.name }}</span>
                  <span class="fl-run-shape">{{ info(node).run.error ? "stopped" : info(node).run.shape }}</span>
                </div>
                <img v-if="info(node).run.img && !info(node).run.error" :src="info(node).run.img" draggable="false" alt="" />
                <div v-if="info(node).run.text && !info(node).run.error" class="fl-run-text">{{ info(node).run.text }}</div>
              </div>
              <div v-if="info(node).excerpt" class="fl-excerpt">{{ info(node).excerpt }}</div>
              <div v-if="info(node).preview" class="fl-preview" v-html="safe(info(node).preview)"></div>
              <div v-if="(info(node).marks || []).length" class="fl-marks">
                <span v-for="mark in info(node).marks" :key="mark" class="material-symbols-rounded">{{ MARKS[mark] }}</span>
              </div>
            </div>
            <Handle type="source" :position="Position.Right" />
          </div>
        </template>

        <template #node-note="node">
          <NodeResizer :min-width="140" :min-height="60" :is-visible="node.selected" color="#0071e3" />
          <div class="fl-note" :class="['fl-note-' + (node.data.color || 'yellow'), { 'fl-flash': flash.includes(node.id) }]">
            <div v-if="node.data.html" class="fl-note-body" v-html="safe(node.data.html)"></div>
            <div v-else class="fl-placeholder">Double-click to write</div>
          </div>
        </template>

        <template #node-image="node">
          <NodeResizer :min-width="80" :min-height="60" :is-visible="node.selected" color="#0071e3" />
          <div class="fl-media" :class="{ 'fl-flash': flash.includes(node.id) }">
            <img :src="node.data.url" draggable="false" @load="imageLoaded(node, $event)" />
            <div class="fl-media-name">{{ node.data.name }}</div>
          </div>
        </template>

        <template #node-html="node">
          <NodeResizer :min-width="220" :min-height="160" :is-visible="node.selected" color="#0071e3" />
          <div class="fl-media fl-html" :class="{ 'fl-live': live === node.id || picking === node.id, 'fl-picking': picking === node.id, 'fl-flash': flash.includes(node.id) }">
            <div class="fl-media-bar">
              <span class="material-symbols-rounded">code</span>
              <span class="fl-media-title">{{ picking === node.id ? "Click the part to change" : node.data.name }}</span>
              <button class="fl-tool nodrag" :class="{ on: picking === node.id }" @click.stop="pickIn(node)"
                      :title="picking === node.id ? 'Stop pointing' : 'Point at a part of this figure, then tell the AI what to change'">
                <span class="material-symbols-rounded">{{ picking === node.id ? "close" : "edit" }}</span>
              </button>
              <button class="fl-tool nodrag" @click.stop="$emit('toblocks', { node: node.id, name: node.data.name })"
                      title="Rebuild this figure as blocks on the board (AI)">
                <span class="material-symbols-rounded">account_tree</span>
              </button>
              <button class="fl-small nodrag" @click.stop="live = live === node.id ? null : node.id; picking = null">{{ live === node.id ? "Done" : "Use" }}</button>
            </div>
            <iframe :srcdoc="figureDoc(node)" :sandbox="SANDBOX" :data-node="node.id"
                    :class="{ 'nodrag nowheel nopan': live === node.id || picking === node.id }"></iframe>
          </div>
        </template>

        <template #node-file="node">
          <div class="fl-file" :class="{ 'fl-flash': flash.includes(node.id) }">
            <span class="material-symbols-rounded fl-file-icon">{{ FILE_ICONS[node.data.kind] || "draft" }}</span>
            <div class="fl-file-text">
              <div class="fl-file-name">{{ node.data.name }}</div>
              <div class="fl-file-kind">Double-click to open</div>
            </div>
          </div>
        </template>

        <template #node-frame="node">
          <NodeResizer :min-width="40" :min-height="24" :is-visible="node.selected" color="#0071e3" />
          <div class="fl-frame" :class="{ 'fl-frame-on': onImage(node), 'fl-flash': flash.includes(node.id) }">
            <div class="fl-frame-tag" :title="node.data.name">
              <span class="fl-frame-name">{{ node.data.name || "Frame" }}</span>
              <span v-if="node.data.repeat" class="fl-repeat">×{{ node.data.repeat }}</span>
              <span v-for="mark in info(node).marks || []" :key="mark" class="material-symbols-rounded fl-frame-mark">{{ MARKS[mark] }}</span>
            </div>
          </div>
        </template>
      </VueFlow>

      <div v-if="empty" class="sm-empty">
        <div class="sm-empty-card sm-glass">
          <span class="material-symbols-rounded sm-empty-glyph">dashboard_customize</span>
          <div class="sm-empty-title">An empty board</div>
          <div class="sm-empty-text">Drag parts from the Library, drop images, HTML figures or PDFs here, ask the AI, or start from a ready-made model:</div>
          <div class="sm-empty-buttons">
            <button v-for="item in templates" :key="item.id" @click="add(item)">{{ item.caption }}</button>
          </div>
        </div>
      </div>

      <div v-if="pickedLayers.length && !steps" class="sm-pickbar sm-glass" :class="{ 'sm-pickbar-beside': showPanel }">
        <span class="material-symbols-rounded sm-pickbar-icon">select</span>
        <span class="sm-pickbar-count">{{ pickedLayers.length === 1 ? (pickedLayers[0].data.name || "1 block") : pickedLayers.length + " blocks" }} selected</span>
        <span class="sm-pickbar-tip">Drag a box or {{ isMac ? "⌘" : "Ctrl" }}+click to pick more</span>
        <button class="sm-pickbar-run" @click="runPicked" title="Run only these blocks, and the blocks that feed them">
          <span class="material-symbols-rounded">play_arrow</span>Run Selected
        </button>
        <button class="sm-pickbar-clear" @click="clearPicked" title="Clear the selection">
          <span class="material-symbols-rounded">close</span>
        </button>
      </div>

      <div class="sm-toolbar sm-glass">
        <template v-if="back && back.url">
          <button class="sm-back-chip" @click="goBack" :title="'Back to ' + back.title">
            <span class="material-symbols-rounded">chevron_left</span><span class="sm-label sm-back-text">{{ back.title }}</span>
          </button>
          <span class="sm-sep"></span>
        </template>
        <button :class="{ on: showPanel }" @click="showPanel = !showPanel" title="Library of ML parts">
          <span class="material-symbols-rounded">widgets</span><span class="sm-label">Library</span>
        </button>
        <span class="sm-sep"></span>
        <button @click="add({ note: true })" title="Add a note"><span class="material-symbols-rounded">sticky_note_2</span></button>
        <button @click="add({ frame: true })" title="Add a frame: a group of blocks"><span class="material-symbols-rounded">crop_free</span></button>
        <button @click="pickFiles" title="Add images, HTML figures or PDFs"><span class="material-symbols-rounded">add_photo_alternate</span></button>
        <span class="sm-sep"></span>
        <button @click="fit" title="Show everything"><span class="material-symbols-rounded">fit_screen</span></button>
        <button :class="{ on: hand }" @click="hand = !hand"
                :title="hand ? 'Hand: dragging moves the board. Tap to select by dragging again' : 'Drag on the board to select blocks in a box. Tap for the hand, to move the board by dragging (or hold Space, or drag with the right mouse button)'">
          <span class="material-symbols-rounded">{{ hand ? "pan_tool" : "arrow_selector_tool" }}</span>
        </button>
        <button @click="full = !full" :title="full ? 'Exit full screen (Esc)' : 'Full screen'">
          <span class="material-symbols-rounded">{{ full ? "close_fullscreen" : "open_in_full" }}</span>
        </button>
        <button :class="{ on: steps }" @click="toggleSteps" title="Play the data through the board, block by block (← →)">
          <span class="material-symbols-rounded">{{ steps ? "stop_circle" : "play_circle" }}</span><span class="sm-label">Steps</span>
        </button>
        <span class="sm-sep"></span>
        <button class="sm-ai-button" :class="{ on: aiOpen }" @click="toggleAi" title="Ask the AI to explain or change this board">
          <span class="material-symbols-rounded">auto_awesome</span><span class="sm-label">Ask AI</span>
        </button>
        <span v-if="uploading" class="sm-check"><span class="material-symbols-rounded sm-spin">progress_activity</span><span class="sm-label">Adding…</span></span>
        <button v-else-if="problems.length" class="sm-check sm-check-bad" @click="showProblem" title="Show the first problem">
          <span class="material-symbols-rounded">flag</span><span>{{ problems.length }}<span class="sm-label">{{ problems.length === 1 ? " problem" : " problems" }}</span></span>
        </button>
        <span v-else-if="fits" class="sm-check sm-check-ok" title="Every connected shape fits">
          <span class="material-symbols-rounded">check_circle</span><span class="sm-label">Shapes fit</span>
        </span>
        <input ref="picker" type="file" multiple hidden @change="picked" />
      </div>

      <div v-if="showPanel" class="sm-panel sm-glass">
        <div class="sm-tabs">
          <button :class="{ on: tab === 'library' }" @click="tab = 'library'">Library</button>
          <button :class="{ on: tab === 'media' }" @click="tab = 'media'">Files</button>
        </div>
        <input class="sm-search" v-model="query" placeholder="Search" />
        <div class="sm-list">
          <template v-if="tab === 'library'">
            <div v-for="group in groups" :key="group.name">
              <div class="sm-list-title">{{ group.name }}</div>
              <div v-for="item in group.items" :key="item.id" class="sm-item" :class="'fl-c-' + item.color"
                   draggable="true" @dragstart="drag($event, item)" @click="add(item)" title="Drag onto the board, or click to add">
                <span class="material-symbols-rounded sm-item-icon">{{ item.icon }}</span>
                <div class="sm-item-text"><div class="sm-item-name">{{ item.caption }}</div><div class="sm-item-hint">{{ item.hint }}</div></div>
                <button v-if="item.id.startsWith('mine:')" class="sm-item-forget" title="Remove from My parts"
                        @click.stop="$emit('forget', item.caption)"><span class="material-symbols-rounded">close</span></button>
              </div>
            </div>
            <div v-if="!groups.length" class="sm-list-empty">Nothing found. Try “Custom layer” and save it to My parts.</div>
          </template>
          <template v-else>
            <div class="sm-list-title">This part’s files</div>
            <div v-for="file in files" :key="file.url" class="sm-item" draggable="true" @dragstart="drag($event, file)" @click="add(file)">
              <img v-if="file.media === 'image'" class="sm-item-thumb" :src="file.url" />
              <span v-else class="material-symbols-rounded sm-item-icon">{{ file.media === 'html' ? 'code' : (FILE_ICONS[file.kind] || 'draft') }}</span>
              <div class="sm-item-text"><div class="sm-item-name">{{ file.name }}</div><div class="sm-item-hint">{{ file.media === 'image' ? 'Image' : file.media === 'html' ? 'HTML figure' : 'File' }}</div></div>
            </div>
            <div class="sm-list-empty">Drop files from your computer onto the board, paste a screenshot, or use <span class="material-symbols-rounded">add_photo_alternate</span> above.</div>
          </template>
        </div>
      </div>

      <div v-if="stepView" class="sm-step-card sm-glass">
        <div class="sm-step-top">
          <span class="sm-step-count">Step {{ step + 1 }} of {{ steps.length }}</span>
          <button class="sm-step-close" @click="stopSteps" title="Stop (Esc)"><span class="material-symbols-rounded">close</span></button>
        </div>
        <div class="sm-step-name" :class="'fl-c-' + stepView.spec.color">
          <span class="material-symbols-rounded sm-step-icon">{{ stepView.spec.icon }}</span>
          <span>{{ stepView.node.data.name }}</span>
        </div>
        <div class="sm-step-hint">{{ stepView.spec.hint }}</div>
        <div class="sm-step-shapes">
          <template v-for="(shape, n) in stepView.info.inputs || []" :key="n"><code>{{ shape }}</code><span v-if="n < stepView.info.inputs.length - 1">+</span></template>
          <span class="material-symbols-rounded">arrow_forward</span>
          <code class="sm-step-out" :class="{ bad: stepView.info.error }">{{ stepView.info.shape || "?" }}</code>
        </div>
        <div v-if="stepView.info.error" class="sm-step-problem">{{ stepView.info.error }}</div>
        <div v-if="stepView.info.excerpt" class="sm-step-note">{{ stepView.info.excerpt }}</div>
        <div class="sm-step-nav">
          <button @click="moveStep(-1)" :disabled="step === 0"><span class="material-symbols-rounded">chevron_left</span>Back</button>
          <button v-if="stepView.inside" class="sm-step-inside" @click="openStep"><span class="material-symbols-rounded">zoom_in</span>Look inside</button>
          <button @click="moveStep(1)" :disabled="step === steps.length - 1">Next<span class="material-symbols-rounded">chevron_right</span></button>
        </div>
      </div>

      <div class="sm-inspector-slot"><slot></slot></div>
    </div>
  `,
};
