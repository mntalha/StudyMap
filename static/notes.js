// Notes you write in directly: Markdown with math, pictures and tables, shown as it will look (Milkdown Crepe).
// The text is saved as Markdown in the part's notes.md; pictures go to the part's files/ and are linked as files/name.
import { Crepe, replaceAll } from "studymap-crepe";

const SAVE_AFTER_MS = 700;

function loadStyle() {
  if (document.getElementById("studymap-crepe-style")) return;
  const link = document.createElement("link");
  link.id = "studymap-crepe-style";
  link.rel = "stylesheet";
  link.href = import.meta.resolve("studymap-crepe/index.css");
  document.head.appendChild(link);
}

export default {
  template: `<div class="sm-editor"></div>`,
  props: {
    markdown: String, // the notes as saved
    path: String, // the part, for its files: /files/<path>/<name>
    uploadUrl: String, // where pictures are sent: POST with the X-StudyMap header
    token: String,
    placeholder: String,
  },
  async mounted() {
    loadStyle();
    const upload = (file) => this.upload(file);
    this.crepe = new Crepe({
      root: this.$el,
      defaultValue: this.markdown || "",
      features: { [Crepe.Feature.TopBar]: false },
      featureConfigs: {
        [Crepe.Feature.Placeholder]: { text: this.placeholder || "", mode: "doc" },
        [Crepe.Feature.ImageBlock]: {
          onUpload: upload, inlineOnUpload: upload, blockOnUpload: upload,
          proxyDomURL: (url) => this.fileUrl(url),
        },
      },
    });
    this.crepe.on((api) => {
      api.markdownUpdated((ctx, markdown) => this.changed(markdown));
      api.blur(() => this.flush());
    });
    await this.crepe.create();
    this.saved = this.crepe.getMarkdown(); // as the editor writes it, so opening the notes doesn't count as a change
    window.addEventListener("pagehide", this.flush);
    document.addEventListener("selectionchange", this.remember);
  },
  beforeUnmount() {
    window.removeEventListener("pagehide", this.flush);
    document.removeEventListener("selectionchange", this.remember);
    this.flush();
    this.crepe?.destroy();
  },
  methods: {
    remember() {
      // the last text selected in the notes, for "Explain more" (on phones, tapping a button clears the selection)
      const selected = document.getSelection();
      const text = selected ? selected.toString().trim() : "";
      if (text && this.$el.contains(selected.anchorNode)) this.selected = text;
    },
    changed(markdown) {
      if (markdown === this.saved) return;
      this.waiting = markdown;
      clearTimeout(this.timer);
      this.timer = setTimeout(() => this.flush(), SAVE_AFTER_MS);
    },
    flush() {
      // save what is typed now (also before the AI reads the notes, or the page is left)
      clearTimeout(this.timer);
      this.timer = null;
      if (this.waiting === undefined || this.waiting === this.saved) return;
      this.saved = this.waiting;
      this.waiting = undefined;
      this.$emit("change", this.saved);
    },
    fileUrl(url) {
      return /^files\//.test(url) ? `/files/${this.path}/${url.slice(6)}` : url;
    },
    async upload(file) {
      const body = new FormData();
      body.append("file", file, file.name || "picture.png");
      const response = await fetch(this.uploadUrl, { method: "POST", body, headers: { "X-StudyMap": this.token } });
      if (!response.ok) throw new Error(`upload failed: ${response.status}`);
      const { name } = await response.json();
      this.$emit("uploaded", name);
      return `files/${encodeURIComponent(name)}`;
    },

    // ---------- called from Python ----------
    setMarkdown(markdown) {
      // the notes changed outside the editor (the AI, Undo, Explain more): show them, without saving them back
      if (!this.crepe) return;
      clearTimeout(this.timer);
      this.waiting = undefined;
      this.crepe.editor.action(replaceAll(markdown || "", true));
      this.saved = this.crepe.getMarkdown();
    },
    selection() {
      const text = this.selected || "";
      this.selected = "";
      return text;
    },
  },
};
