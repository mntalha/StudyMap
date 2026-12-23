// The page open on the tablet. Strokes being written are drawn at once on top; when the tablet saves the page
// (a few seconds after you stop), the real page replaces them.
export default {
  template: `
    <div class="sm-live-paper" :style="{ aspectRatio: width + ' / ' + height }">
      <img v-if="url" :src="url" draggable="false" alt="" />
      <svg :viewBox="'0 0 ' + width + ' ' + height" preserveAspectRatio="xMinYMin meet">
        <path v-for="(d, id) in paths" :key="id" :d="d" />
      </svg>
    </div>`,
  props: {
    url: String, // a picture of the page as saved
    width: { type: Number, default: 1620 },
    height: { type: Number, default: 2160 },
  },
  data() {
    return { paths: {} };
  },
  methods: {
    ink(batch) {
      // [[stroke, x, y, pressure], ...] in screen pixels: the page, when it isn't zoomed or scrolled
      const paths = { ...this.paths };
      for (const [stroke, x, y] of batch) {
        paths[stroke] = paths[stroke] ? `${paths[stroke]}L${x} ${y}` : `M${x} ${y}L${x} ${y}`;
      }
      this.paths = paths;
    },
    clear() {
      this.paths = {};
    },
  },
};
