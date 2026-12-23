// The page you are writing on, sized to fit its box like a sheet of paper on a desk. A longer page scrolls.
// Strokes being written (from the tablet) are drawn at once on top; when the saved page arrives, it replaces them.
export default {
  template: `
    <div class="sm-live-box" ref="box">
      <div class="sm-live-paper" :style="paperStyle" @click="url && $emit('open')">
        <img v-if="url" :src="url" draggable="false" alt="" @load="loaded" />
        <svg :viewBox="'0 0 ' + width + ' ' + height" preserveAspectRatio="xMinYMin meet">
          <path v-for="(d, id) in paths" :key="id" :d="d" />
        </svg>
        <div v-if="blank" class="sm-live-blank">{{ blank }}</div>
      </div>
    </div>`,
  props: {
    url: String, // a picture of the page as saved
    blank: String, // what the sheet says when nothing is written on it
  },
  data() {
    return { paths: {}, width: 1620, height: 2160, boxWidth: 0, boxHeight: 0, waiting: false };
  },
  computed: {
    paperStyle() {
      // as wide as a whole standard (3:4) page fits in the box; then as long as the page is
      const width = Math.min(this.boxWidth, this.boxHeight * 0.75) || this.boxWidth;
      return { width: `${width}px`, height: `${(width * this.height) / this.width}px` };
    },
  },
  watch: {
    url(now) {
      if (now) this.waiting = true; // the quick strokes stay until the saved page shows
      else this.paths = {};
    },
  },
  mounted() {
    const measure = () => {
      const style = getComputedStyle(this.$refs.box);
      this.boxWidth = this.$refs.box.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight);
      this.boxHeight = this.$refs.box.clientHeight - parseFloat(style.paddingTop) - parseFloat(style.paddingBottom);
    };
    this.observer = new ResizeObserver(measure);
    this.observer.observe(this.$refs.box);
    measure();
  },
  unmounted() {
    this.observer?.disconnect();
  },
  methods: {
    loaded(event) {
      const picture = event.target;
      if (picture.naturalWidth && picture.naturalHeight) {
        this.width = picture.naturalWidth;
        this.height = picture.naturalHeight;
      }
      if (this.waiting) this.paths = {};
      this.waiting = false;
    },
    ink(batch) {
      // [[stroke, x, y, pressure], ...] in screen pixels: the page, when it isn't zoomed or scrolled
      const paths = { ...this.paths };
      for (const [stroke, x, y] of batch) {
        paths[stroke] = paths[stroke] ? `${paths[stroke]}L${x} ${y}` : `M${x} ${y}L${x} ${y}`;
      }
      this.paths = paths;
      const box = this.$refs.box;
      const y = (batch[batch.length - 1][2] / this.height) * box.scrollHeight;
      if (y < box.scrollTop || y > box.scrollTop + box.clientHeight) box.scrollTop = y - box.clientHeight / 2;
    },
  },
};
