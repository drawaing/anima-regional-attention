// Anima Regional Attention: region colours and an eraser inside the mask
// canvas toolbar, next to the brush width, like Forge's inpaint canvas.
(() => {
    // Keep in step with MASK_COLORS in scripts/anima_regional_attention.py.
    const PALETTE = [
        ["A", "#ff3030", "빨강"],
        ["B", "#3060ff", "파랑"],
        ["C", "#30d040", "초록"],
        ["D", "#ffd020", "노랑"],
        ["E", "#20d8e8", "하늘"],
        ["F", "#d040ff", "보라"],
    ];
    const BRUSH_ALPHA = 55;

    function fire(input, value) {
        input.value = value;
        input.dispatchEvent(new Event("input", { bubbles: true }));
    }

    function setup(root) {
        if (!root || root.dataset.rgnPalette) return;
        const box = root.querySelector(".forge-toolbar-box-b");
        const color = root.querySelector("input[type=color]");
        const alpha = root.querySelector("input[id^=scribbleAlpha_]");
        const indicator = root.querySelector("[id^=scribbleIndicator_]");
        if (!box || !color || !alpha) return;
        root.dataset.rgnPalette = "1";

        const bar = document.createElement("div");
        bar.className = "rgn-palette";
        const buttons = [];
        const select = (button) => {
            buttons.forEach((b) => b.classList.toggle("active", b === button));
        };

        for (const [letter, hex, name] of PALETTE) {
            const b = document.createElement("button");
            b.type = "button";
            b.className = "rgn-swatch";
            b.style.setProperty("--rgn-color", hex);
            b.textContent = letter;
            b.title = `${letter} ${name}  (M=${letter})`;
            b.addEventListener("click", (e) => {
                e.preventDefault();
                fire(color, hex);
                fire(alpha, BRUSH_ALPHA);
                if (indicator) indicator.style.border = "1px solid";
                select(b);
            });
            buttons.push(b);
            bar.appendChild(b);
        }

        const eraser = document.createElement("button");
        eraser.type = "button";
        eraser.className = "rgn-swatch rgn-eraser";
        eraser.title = "지우개 (Shift를 누른 채로 그려도 지워져요)";
        eraser.innerHTML =
            '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2"' +
            ' stroke-linecap="round" stroke-linejoin="round"><path d="M7 21h10"/>' +
            '<path d="M5.5 13.5 13 6a2.1 2.1 0 0 1 3 0l3 3a2.1 2.1 0 0 1 0 3l-7.5 7.5a2.1 2.1 0 0 1-3 0l-3-3a2.1 2.1 0 0 1 0-3Z"/>' +
            '<path d="m9 10 5 5"/></svg>';
        eraser.addEventListener("click", (e) => {
            e.preventDefault();
            fire(alpha, 0);
            if (indicator) indicator.style.border = "2px dotted";
            select(eraser);
        });
        buttons.push(eraser);
        bar.appendChild(eraser);

        box.insertBefore(bar, box.firstChild);
        // The canvas starts with colour A.
        const start = PALETTE.findIndex(([, hex]) => hex === String(color.value).toLowerCase());
        select(buttons[start >= 0 ? start : 0]);
    }

    function scan() {
        for (const tab of ["txt2img", "img2img"]) setup(document.getElementById(`rgn_mask_${tab}`));
    }

    onUiLoaded(scan);
    onAfterUiUpdate(scan);
})();

// Fold the long mask string wherever generation info is shown. Display only:
// image metadata and what gets sent to txt2img are untouched. Click to unfold.
(() => {
    const AREAS = ["html_info_txt2img", "html_info_img2img", "html_info_extras", "tab_pnginfo"];
    const MASK = /(Regional Attn mask: "?)(\d+x\d+\|\d+x\d+\|[A-Za-z0-9+/=]+)/;

    function fold(node) {
        const m = MASK.exec(node.data);
        if (!m) return;
        const value = node.splitText(m.index + m[1].length);
        value.splitText(m[2].length);
        const span = document.createElement("span");
        span.className = "rgn-mask-info";
        span.title = "클릭하면 마스크 정보를 펼치거나 접어요";
        span.addEventListener("click", () => span.classList.toggle("open"));
        value.replaceWith(span);
        // Zero-size text, not display:none, so copying the info keeps the mask.
        const text = document.createElement("span");
        text.className = "rgn-mask-text";
        text.appendChild(value);
        span.appendChild(text);
    }

    function scan() {
        // By id: a selector list walks the whole page, which is slow with many LoRA cards.
        for (const id of AREAS) {
            const area = document.getElementById(id);
            if (!area || !area.textContent.includes("Regional Attn mask: ")) continue;
            const walker = document.createTreeWalker(area, NodeFilter.SHOW_TEXT);
            const nodes = [];
            while (walker.nextNode()) nodes.push(walker.currentNode);
            nodes.forEach(fold);
        }
    }

    onAfterUiUpdate(scan);
})();

// Position tabs. The open tab (box or mask) decides where M=A, M=B... are. The
// state lives in a hidden textbox as "box A=0@0.5/0@1 B=0.5@1/0@1".
(() => {
    // Keep in step with MASK_COLORS in scripts/anima_regional_attention.py.
    const SLOTS = [
        ["A", "#ff3030", 0],
        ["B", "#3060ff", 228],
        ["C", "#30d040", 120],
        ["D", "#ffd020", 50],
        ["E", "#20d8e8", 185],
        ["F", "#d040ff", 290],
    ];
    const LETTERS = SLOTS.map((s) => s[0]);
    const MIN = 0.05;
    const SNAP_PX = 8;
    const HANDLES = ["n", "s", "w", "e", "nw", "ne", "sw", "se"];
    const editors = {};

    const byId = (id) => document.getElementById(id);
    const round = (v) => Math.round(v * 1000) / 1000;
    const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
    const flip = (b) => ({ x0: b.y0, x1: b.y1, y0: b.x0, y1: b.x1 });

    function el(tag, cls, text) {
        const e = document.createElement(tag);
        if (cls) e.className = cls;
        if (text) e.textContent = text;
        if (tag === "button") e.type = "button";
        return e;
    }

    function parse(text) {
        const out = { mode: "box", boxes: {}, hasBoxes: false };
        for (const part of String(text || "").trim().split(/\s+/)) {
            if (part === "box" || part === "mask") out.mode = part;
            const m = /^([A-F])=([\d.]+)@([\d.]+)\/([\d.]+)@([\d.]+)$/.exec(part);
            if (!m) continue;
            const [x0, x1, y0, y1] = m.slice(2).map(Number);
            if (!(x1 > x0 && y1 > y0)) continue;
            delete out.boxes[m[1]]; // a repeated letter counts where it comes last
            out.boxes[m[1]] = { x0, x1, y0, y1 };
            out.hasBoxes = true;
        }
        return out;
    }

    // Letters whose colour is painted, judged like masks_from_canvas in Python.
    function paintedLetters(tab) {
        const root = byId(`rgn_mask_${tab}`);
        if (!root) return null;
        const read = (source, w, h) => {
            const found = new Set();
            if (!source || w < 2 || h < 2) return found;
            const c = document.createElement("canvas");
            const k = Math.min(1, 160 / Math.max(w, h));
            c.width = Math.max(1, Math.round(w * k));
            c.height = Math.max(1, Math.round(h * k));
            const ctx = c.getContext("2d", { willReadFrequently: true });
            ctx.drawImage(source, 0, 0, c.width, c.height);
            const d = ctx.getImageData(0, 0, c.width, c.height).data;
            for (let i = 0; i < d.length; i += 4) {
                if (d[i + 3] < 8) continue;
                const [r, g, b] = [d[i], d[i + 1], d[i + 2]];
                const mx = Math.max(r, g, b);
                if (!mx || (mx - Math.min(r, g, b)) / mx < 0.25) continue;
                const hue = ((Math.atan2(Math.sqrt(3) * (g - b), 2 * r - g - b) * 180) / Math.PI + 360) % 360;
                let best = null;
                let gap = 45;
                for (const [letter, , h0] of SLOTS) {
                    const dist = Math.min(Math.abs(hue - h0), 360 - Math.abs(hue - h0));
                    if (dist <= gap) [best, gap] = [letter, dist];
                }
                if (best) found.add(best);
            }
            return found;
        };
        try {
            const strokes = root.querySelector("canvas");
            const found = read(strokes, strokes?.width, strokes?.height);
            if (found.size) return found;
            const image = root.querySelector("img.forge-image");
            return read(image, image?.naturalWidth, image?.naturalHeight);
        } catch {
            return null;
        }
    }

    function picture(url) {
        return new Promise((resolve, reject) => {
            const image = new Image();
            image.onload = () => resolve(image);
            image.onerror = () => reject(new Error("not a picture"));
            image.src = url;
        });
    }

    // Width/Height to generate at for a picture of this shape. Sizes the model
    // handles are kept; upscaled results and photos come down to about 1 MP.
    function fitSize(w, h) {
        if (w % 8 === 0 && h % 8 === 0 && w * h <= 1.6e6 && Math.min(w, h) >= 256) return [w, h];
        const k = Math.sqrt((1024 * 1024) / (w * h));
        const to = (v, step) => clamp(Math.round((v * k) / step) * step, 64, 2048);
        const size = [to(w, 64), to(h, 64)];
        return sameShape(size[0] / size[1], w / h) ? size : [to(w, 8), to(h, 8)];
    }

    const sameShape = (a, b) => Math.abs(a / b - 1) < 0.01;

    class Editor {
        constructor(tab) {
            this.tab = tab;
            this.mode = "box";
            this.boxes = {}; // key order is the stacking order, front box last
            this.selected = null;
            this.nodes = {};
            this.painted = new Set();
            this.backdrop = "";
            this.history = [];
            this.at = -1;
            this.buildTabs();
            this.buildStage();
            this.load(this.input()?.value);
            this.setBackdrop(this.input("backdrop")?.value || "");
            this.render();
            this.record();
            const prompt = byId(`${tab}_prompt`);
            prompt?.addEventListener("input", () => this.warn());
            document.addEventListener("keydown", (e) => this.shortcut(e), true);
            byId(`rgn_box_blank_${tab}`)?.addEventListener("click", () => this.clear());
            const pane = byId(`rgn_pane_box_${tab}`);
            document.addEventListener("pointerdown", (e) => (this.active = !!pane?.contains(e.target)), true);
            this.dropTarget(pane);
            const mask = byId(`rgn_pane_mask_${tab}`);
            // A picture put on the mask canvas brings its shape along; strokes and
            // loaded generation info do not. "load" does not bubble, hence capture.
            const expect = () => (this.expectPicture = Date.now());
            for (const name of ["drop", "change", "paste"]) mask?.addEventListener(name, expect, true);
            byId(`rgn_mask_guide_${tab}`)?.addEventListener("click", expect);
            byId(`rgn_mask_auto_${tab}`)?.addEventListener("click", expect);
            mask?.addEventListener("load", (e) => {
                if (!e.target.matches?.("img.forge-image") || Date.now() - (this.expectPicture || 0) > 15000) return;
                this.expectPicture = 0;
                this.useShape(e.target.naturalWidth, e.target.naturalHeight);
            }, true);
            mask?.addEventListener("pointerup", () => this.repaint());
            mask?.addEventListener("click", () => this.repaint());
        }

        input(name = "layout") {
            return byId(`rgn_${name}_${this.tab}`)?.querySelector("textarea, input");
        }

        buildTabs() {
            const head = el("div", "rgn-tabs");
            head.setAttribute("role", "tablist");
            this.tabButtons = {};
            for (const [mode, name] of [["box", "박스"], ["mask", "마스크"]]) {
                const b = el("button", "rgn-tab", name);
                b.setAttribute("role", "tab");
                b.addEventListener("click", () => {
                    this.mode = mode;
                    this.render();
                    this.save();
                });
                this.tabButtons[mode] = b;
                head.appendChild(b);
            }
            head.appendChild(el("span", "rgn-tab-note", "켜진 탭의 위치로 생성해요"));
            this.warning = el("div", "rgn-warning");
            byId(`rgn_tabs_${this.tab}`).replaceChildren(head, this.warning);
        }

        buildStage() {
            const bar = el("div", "rgn-box-bar");
            this.addButtons = {};
            for (const [letter, color] of SLOTS) {
                const b = el("button", "rgn-add", `+ ${letter}`);
                b.style.setProperty("--rgn-color", color);
                b.addEventListener("click", () => {
                    if (this.boxes[letter]) this.remove(letter);
                    else this.add(letter);
                });
                this.addButtons[letter] = b;
                bar.appendChild(b);
            }
            this.undoButton = el("button", "rgn-undo", "↶");
            this.undoButton.title = "되돌리기 (Ctrl+Z)";
            this.undoButton.addEventListener("click", () => this.travel(-1));
            this.redoButton = el("button", "rgn-undo", "↷");
            this.redoButton.title = "다시 하기 (Ctrl+Y, Ctrl+Shift+Z)";
            this.redoButton.addEventListener("click", () => this.travel(1));
            bar.append(this.undoButton, this.redoButton);
            this.turnButton = el("button", "rgn-turn");
            this.turnButton.addEventListener("click", () => this.turn());
            bar.appendChild(this.turnButton);
            this.splitButtons = [2, 3].map((n) => {
                const b = el("button", "rgn-split", `${n}명`);
                b.addEventListener("click", () => this.split(n));
                bar.appendChild(b);
                return b;
            });
            this.layerButtons = [["맨 앞으로", true], ["맨 뒤로", false]].map(([name, front]) => {
                const b = el("button", "rgn-layer", name);
                b.title = front ? "고른 박스를 맨 위로 올려요. 겹친 곳은 위에 있는 박스가 가져가요" : "고른 박스를 맨 아래로 내려요";
                b.addEventListener("click", () => this.restack(front));
                bar.appendChild(b);
                return b;
            });
            this.stage = el("div", "rgn-stage");
            this.fill = el("canvas", "rgn-fill");
            this.stage.appendChild(this.fill);
            this.stage.addEventListener("pointerdown", (e) => {
                if (e.target === this.stage) this.select(null);
            });
            this.hint = el("div", "rgn-stage-hint", "2명을 누르거나 + A로 박스를 추가하세요. 그림을 끌어다 놓아도 돼요");
            this.stage.appendChild(this.hint);
            const help = el("div", "rgn-box-help", "끌어서 옮기고 모서리로 크기를 바꿔요. 겹친 곳은 위에 있는 박스가 가져가니 앞사람을 맨 앞으로 두세요. 프롬프트에는 <rgn M=A> … </rgn> 처럼 적어 주세요.");
            byId(`rgn_boxes_${this.tab}`).replaceChildren(bar, this.stage, help);
        }

        // Undo history: one entry per finished change, boxes and picture together.
        record(merge = "") {
            const now = { boxes: JSON.stringify(this.boxes), backdrop: this.backdrop, size: this.size() };
            const top = this.history[this.at];
            if (top && top.boxes === now.boxes && top.backdrop === now.backdrop) return;
            const time = Date.now();
            // Held arrow keys, or a picture and boxes arriving together, undo as one.
            const same = merge && this.merge === merge && time - this.mergeTime < 1000 && this.at > 0;
            this.merge = merge;
            this.mergeTime = time;
            this.history.length = this.at + 1;
            if (same) this.history[this.at] = now;
            else this.history.push(now);
            if (this.history.length > 100) this.history.shift();
            this.at = this.history.length - 1;
            this.historyButtons();
        }

        historyButtons() {
            this.undoButton.disabled = this.at <= 0;
            this.redoButton.disabled = this.at >= this.history.length - 1;
        }

        travel(step) {
            const to = this.history[this.at + step];
            if (!to || this.dragging) return;
            this.at += step;
            this.merge = "";
            this.boxes = JSON.parse(to.boxes);
            if (!this.boxes[this.selected]) this.selected = null;
            if (to.backdrop !== this.backdrop) {
                this.setBackdrop(to.backdrop);
                this.write("backdrop", to.backdrop);
                this.setSize(...to.size);
            }
            this.render();
            this.write("layout", this.text());
            this.historyButtons();
        }

        shortcut(e) {
            if (!(e.ctrlKey || e.metaKey) || e.altKey || this.mode !== "box") return;
            // e.code too: with the Korean input mode on, e.key is not a Latin letter.
            const is = (letter) => e.code === `Key${letter}` || e.key.toUpperCase() === letter;
            const step = is("Z") ? (e.shiftKey ? 1 : -1) : is("Y") ? 1 : 0;
            if (!step || !this.stage.offsetParent) return;
            const t = e.target;
            const typing = t.isContentEditable || t.tagName === "TEXTAREA" || (t.tagName === "INPUT" && !["range", "checkbox", "radio", "button"].includes(t.type));
            if (typing || !(this.active || this.stage.matches(":hover"))) return;
            e.preventDefault();
            e.stopPropagation();
            this.travel(step);
        }

        setBackdrop(url) {
            this.backdrop = url;
            this.stage.style.backgroundImage = url ? `url("${url}")` : "";
            this.stage.classList.toggle("has-picture", !!url);
        }

        size() {
            const read = (side) => parseInt(byId(`${this.tab}_${side}`)?.querySelector("input[type=number]")?.value) || 0;
            return [read("width"), read("height")];
        }

        setSize(w, h) {
            for (const [side, value] of [["width", w], ["height", h]]) {
                const input = byId(`${this.tab}_${side}`)?.querySelector("input[type=number]");
                if (!input || !value || Number(input.value) === value) continue;
                input.value = value;
                input.dispatchEvent(new Event("input", { bubbles: true }));
            }
            this.resize();
        }

        // Give Width/Height the shape of a loaded picture, so nothing is stretched.
        useShape(w, h) {
            const [width, height] = this.size();
            if (w < 64 || h < 64 || !width || !height || sameShape(width / height, w / h)) return;
            this.setSize(...fitSize(w, h));
        }

        async usePictureShape(url) {
            const image = await picture(url);
            if (this.backdrop !== url) return; // replaced meanwhile
            this.useShape(image.naturalWidth, image.naturalHeight);
            const top = this.history[this.at];
            if (top?.backdrop === url) top.size = this.size();
        }

        dropTarget(pane) {
            if (!pane) return;
            const usable = (e) => [...(e.dataTransfer?.types || [])].some((t) => t === "Files" || t === "text/uri-list");
            for (const name of ["dragenter", "dragover"]) {
                pane.addEventListener(name, (e) => {
                    if (!usable(e)) return;
                    e.preventDefault();
                    e.stopPropagation();
                    e.dataTransfer.dropEffect = "copy";
                    this.stage.classList.add("dropping");
                });
            }
            pane.addEventListener("dragleave", (e) => {
                if (!pane.contains(e.relatedTarget)) this.stage.classList.remove("dropping");
            });
            pane.addEventListener("drop", (e) => {
                this.stage.classList.remove("dropping");
                if (!usable(e)) return;
                e.preventDefault();
                e.stopPropagation();
                const file = [...e.dataTransfer.files].find((f) => f.type.startsWith("image/"));
                this.drop(file, e.dataTransfer.getData("text/uri-list").split(/\r?\n/)[0]);
            });
        }

        async drop(file, link) {
            let source = "";
            try {
                // Pictures dragged from the results come as a link to this page's server.
                const blob = file || (await (await fetch(link)).blob());
                source = URL.createObjectURL(blob);
                const image = await picture(source);
                const k = Math.min(1, 1536 / Math.max(image.naturalWidth, image.naturalHeight));
                const c = document.createElement("canvas");
                c.width = Math.max(1, Math.round(image.naturalWidth * k));
                c.height = Math.max(1, Math.round(image.naturalHeight * k));
                const ctx = c.getContext("2d");
                ctx.fillStyle = "#fff";
                ctx.fillRect(0, 0, c.width, c.height);
                ctx.drawImage(image, 0, 0, c.width, c.height);
                const url = c.toDataURL("image/jpeg", 0.9);
                this.setBackdrop(url);
                this.useShape(image.naturalWidth, image.naturalHeight);
                this.record();
                this.write("backdrop", url);
            } catch {
                this.notice = "그림을 읽지 못했어요. 이미지 파일을 끌어다 놓아 주세요.";
                this.warn();
                setTimeout(() => {
                    this.notice = "";
                    this.warn();
                }, 5000);
            } finally {
                if (source) URL.revokeObjectURL(source);
            }
        }

        // Move the selected box to the front or the back of the stack.
        restack(front) {
            const letter = this.selected;
            const { [letter]: box, ...rest } = this.boxes;
            if (!box) return;
            this.boxes = front ? { ...rest, [letter]: box } : { [letter]: box, ...rest };
            this.render();
            this.save();
        }

        clear() {
            this.boxes = {};
            this.selected = null;
            this.setBackdrop("");
            this.write("backdrop", "");
            this.render();
            this.save();
        }

        // Side by side <-> one above the other: left becomes top, and back again.
        turn() {
            this.stacked = !this.stacked;
            for (const l in this.boxes) this.boxes[l] = flip(this.boxes[l]);
            this.render();
            this.save();
        }

        // The direction follows the boxes, which also change by hand, undo or loaded info.
        direction() {
            const all = Object.values(this.boxes);
            const spread = (lo, hi) => {
                const mid = all.map((b) => b[lo] + b[hi]);
                return Math.max(...mid) - Math.min(...mid);
            };
            let d = 0;
            if (all.length > 1) d = spread("y0", "y1") - spread("x0", "x1");
            else if (all.length) d = all[0].x1 - all[0].x0 - (all[0].y1 - all[0].y0);
            if (Math.abs(d) > 0.005) this.stacked = d > 0;
            this.turnButton.textContent = this.stacked ? "↕ 세로" : "↔ 가로";
            this.turnButton.title = this.stacked ? "지금은 위아래로 놓아요. 누르면 좌우로 바꿔요" : "지금은 좌우로 놓아요. 누르면 위아래로 바꿔요";
            for (const b of this.splitButtons) {
                b.title = `박스를 모두 지우고 ${this.stacked ? "위아래로" : "좌우로"} 똑같이 ${b.textContent[0]}칸을 만들어요`;
            }
        }

        split(n) {
            this.boxes = {};
            for (let i = 0; i < n; i++) {
                const box = { x0: round(i / n), x1: round((i + 1) / n), y0: 0, y1: 1 };
                this.boxes[LETTERS[i]] = this.stacked ? flip(box) : box;
            }
            this.selected = null;
            this.render();
            this.save();
        }

        add(letter) {
            // Widest free column (row when stacked), or the middle when all is taken.
            const taken = Object.values(this.boxes).map((b) => (this.stacked ? flip(b) : b)).sort((a, b) => a.x0 - b.x0);
            let from = 0;
            let gap = [0, 0];
            for (const b of [...taken, { x0: 1, x1: 1 }]) {
                if (b.x0 - from > gap[1] - gap[0]) gap = [from, b.x0];
                from = Math.max(from, b.x1);
            }
            const free = gap[1] - gap[0];
            if (free >= 0.15) {
                const box = { x0: gap[0], x1: round(gap[0] + Math.min(free, 0.5)), y0: 0, y1: 1 };
                this.boxes[letter] = this.stacked ? flip(box) : box;
            } else {
                this.boxes[letter] = { x0: 0.3, x1: 0.7, y0: 0.2, y1: 0.8 };
            }
            this.selected = letter;
            this.render();
            this.save();
        }

        remove(letter) {
            delete this.boxes[letter];
            if (this.selected === letter) this.selected = null;
            this.render();
            this.save();
        }

        select(letter) {
            this.selected = letter;
            this.render();
        }

        node(letter) {
            if (this.nodes[letter]) return this.nodes[letter];
            const n = el("div", "rgn-box");
            n.tabIndex = 0;
            n.style.setProperty("--rgn-color", SLOTS[LETTERS.indexOf(letter)][1]);
            n.appendChild(el("span", "rgn-box-name", letter));
            const x = el("button", "rgn-box-remove", "×");
            x.title = `${letter} 박스 지우기 (Delete)`;
            x.tabIndex = -1;
            x.addEventListener("pointerdown", (e) => e.stopPropagation());
            x.addEventListener("click", () => this.remove(letter));
            n.appendChild(x);
            for (const h of HANDLES) {
                const g = el("i", `rgn-handle rgn-${h}`);
                g.dataset.h = h;
                n.appendChild(g);
            }
            n.addEventListener("pointerdown", (e) => this.drag(e, letter));
            n.addEventListener("keydown", (e) => this.key(e, letter));
            this.nodes[letter] = n;
            return n;
        }

        key(e, letter) {
            const b = this.boxes[letter];
            const step = { ArrowLeft: [-0.01, 0], ArrowRight: [0.01, 0], ArrowUp: [0, -0.01], ArrowDown: [0, 0.01] }[e.key];
            if (e.key === "Delete" || e.key === "Backspace") {
                this.remove(letter);
            } else if (step) {
                const dx = clamp(step[0], -b.x0, 1 - b.x1);
                const dy = clamp(step[1], -b.y0, 1 - b.y1);
                this.boxes[letter] = { x0: round(b.x0 + dx), x1: round(b.x1 + dx), y0: round(b.y0 + dy), y1: round(b.y1 + dy) };
                this.render();
                this.save(`key ${letter}`);
            } else {
                return;
            }
            e.preventDefault();
            e.stopPropagation();
        }

        drag(e, letter) {
            if (e.button !== 0 || this.dragging) return;
            this.dragging = true;
            e.preventDefault();
            const node = this.node(letter);
            this.select(letter);
            node.focus({ preventScroll: true });
            const rect = this.stage.getBoundingClientRect();
            const start = { ...this.boxes[letter] };
            const handle = e.target.dataset?.h || "";
            const others = Object.entries(this.boxes).filter(([l]) => l !== letter).map(([, b]) => b);
            const linesX = [0, 0.5, 1, ...others.flatMap((b) => [b.x0, b.x1])];
            const linesY = [0, 0.5, 1, ...others.flatMap((b) => [b.y0, b.y1])];
            // Distance from v to the nearest line, or null when none is close.
            const snap = (v, lines, size) => {
                let best = null;
                for (const l of lines) {
                    const d = l - v;
                    if (Math.abs(d) * size <= SNAP_PX && (best === null || Math.abs(d) < Math.abs(best))) best = d;
                }
                return best;
            };
            const move = (ev) => {
                if (ev.pointerId !== e.pointerId) return;
                const dx = (ev.clientX - e.clientX) / rect.width;
                const dy = (ev.clientY - e.clientY) / rect.height;
                const b = { ...start };
                if (!handle) {
                    const shift = (lo, hi, d, lines, size) => {
                        const near = [snap(lo + d, lines, size), snap(hi + d, lines, size)].filter((v) => v !== null);
                        near.sort((p, q) => Math.abs(p) - Math.abs(q));
                        return clamp(d + (near[0] || 0), -lo, 1 - hi);
                    };
                    const mx = shift(b.x0, b.x1, dx, linesX, rect.width);
                    const my = shift(b.y0, b.y1, dy, linesY, rect.height);
                    b.x0 += mx; b.x1 += mx; b.y0 += my; b.y1 += my;
                } else {
                    const edge = (v, d, lines, size) => v + d + (snap(v + d, lines, size) || 0);
                    if (handle.includes("w")) b.x0 = clamp(edge(b.x0, dx, linesX, rect.width), 0, b.x1 - MIN);
                    if (handle.includes("e")) b.x1 = clamp(edge(b.x1, dx, linesX, rect.width), b.x0 + MIN, 1);
                    if (handle.includes("n")) b.y0 = clamp(edge(b.y0, dy, linesY, rect.height), 0, b.y1 - MIN);
                    if (handle.includes("s")) b.y1 = clamp(edge(b.y1, dy, linesY, rect.height), b.y0 + MIN, 1);
                }
                for (const k in b) b[k] = round(b[k]);
                this.boxes[letter] = b;
                this.place(letter);
            };
            const end = (ev) => {
                if (ev.pointerId !== e.pointerId) return;
                window.removeEventListener("pointermove", move);
                window.removeEventListener("pointerup", end);
                window.removeEventListener("pointercancel", end);
                this.dragging = false;
                this.save();
            };
            window.addEventListener("pointermove", move);
            window.addEventListener("pointerup", end);
            window.addEventListener("pointercancel", end);
        }

        place(letter) {
            const b = this.boxes[letter];
            const s = this.node(letter).style;
            s.left = `${b.x0 * 100}%`;
            s.top = `${b.y0 * 100}%`;
            s.width = `${(b.x1 - b.x0) * 100}%`;
            s.height = `${(b.y1 - b.y0) * 100}%`;
            this.paint();
        }

        // Tint each spot with the box that gets it: the one in front.
        paint() {
            const c = this.fill;
            c.width = c.height = 600;
            const ctx = c.getContext("2d");
            for (const [letter, b] of Object.entries(this.boxes)) {
                const r = [b.x0 * 600, b.y0 * 600, (b.x1 - b.x0) * 600, (b.y1 - b.y0) * 600];
                ctx.clearRect(...r);
                ctx.globalAlpha = letter === this.selected ? 0.4 : 0.26;
                ctx.fillStyle = SLOTS[LETTERS.indexOf(letter)][1];
                ctx.fillRect(...r);
            }
        }

        render() {
            for (const mode of ["box", "mask"]) {
                const on = mode === this.mode;
                this.tabButtons[mode].classList.toggle("active", on);
                this.tabButtons[mode].setAttribute("aria-selected", String(on));
                byId(`rgn_pane_${mode}_${this.tab}`)?.classList.toggle("rgn-off", !on);
            }
            for (const letter of LETTERS) {
                const has = !!this.boxes[letter];
                const add = this.addButtons[letter];
                add.classList.toggle("active", has);
                add.textContent = has ? letter : `+ ${letter}`;
                add.title = has ? `${letter} 박스 지우기` : `${letter} 박스 추가 (M=${letter})`;
                if (!has) {
                    this.nodes[letter]?.remove();
                    continue;
                }
                const n = this.node(letter);
                if (!n.isConnected) this.stage.appendChild(n);
                n.classList.toggle("selected", letter === this.selected);
                this.place(letter);
            }
            // Page order is stacking order; moving a node drops its focus, so only when needed.
            const order = Object.keys(this.boxes);
            const shown = [...this.stage.querySelectorAll(".rgn-box")];
            if (order.some((l, i) => shown[i] !== this.nodes[l])) {
                const focused = document.activeElement;
                for (const l of order) this.stage.appendChild(this.nodes[l]);
                if (this.stage.contains(focused)) focused.focus({ preventScroll: true });
            }
            this.direction();
            const at = order.indexOf(this.selected);
            this.layerButtons[0].disabled = at < 0 || at === order.length - 1;
            this.layerButtons[1].disabled = at <= 0;
            this.paint();
            this.hint.hidden = order.length > 0;
            this.resize();
            this.repaint();
        }

        resize() {
            const [w, h] = this.size();
            const ratio = (w || 1) / (h || 1);
            if (ratio === this.ratio) return;
            this.ratio = ratio;
            this.stage.style.aspectRatio = String(ratio);
            this.stage.style.width = `min(100%, ${Math.round(420 * ratio)}px)`;
        }

        // The canvas redraws a moment after its textbox or the pointer changes.
        repaint() {
            this.warn();
            if (this.mode !== "mask") return;
            clearTimeout(this.timer);
            this.timer = setTimeout(() => {
                this.painted = paintedLetters(this.tab);
                this.warn();
            }, 300);
        }

        warn() {
            const text = byId(`${this.tab}_prompt`)?.querySelector("textarea")?.value || "";
            const used = new Set();
            for (const m of text.matchAll(/<rgn\s[^<>]*?\bM=([A-F1-6])(?![\w.])[^<>]*>/gi)) {
                const v = m[1].toUpperCase();
                used.add(LETTERS.includes(v) ? v : LETTERS[Number(v) - 1]);
            }
            const has = this.mode === "box" ? (l) => !!this.boxes[l] : (l) => !this.painted || this.painted.has(l);
            const missing = [...used].filter((l) => !has(l)).sort();
            const how = this.mode === "box" ? "박스를 추가해 주세요" : "그 색을 칠해 주세요";
            const message = this.notice ? this.notice : missing.length ? `${missing.join(", ")} 위치가 없어요. ${how}. 없으면 화면 전체에 적용돼요.` : "";
            if (this.warning.textContent !== message) this.warning.textContent = message;
        }

        text() {
            const parts = Object.keys(this.boxes).map((l) => {
                const b = this.boxes[l];
                return `${l}=${b.x0}@${b.x1}/${b.y0}@${b.y1}`;
            });
            return [this.mode, ...parts].join(" ");
        }

        save(merge = "") {
            this.record(merge);
            this.write("layout", this.text());
        }

        write(name, value) {
            const input = this.input(name);
            if (!input || input.value === value) return;
            if (name === "layout") this.seen = value;
            input.value = value;
            input.dispatchEvent(new Event("input", { bubbles: true }));
        }

        // From loaded generation info; "mask" alone keeps the boxes already made.
        load(value) {
            this.seen = value;
            if (!String(value || "").trim() || value === this.text()) return;
            const next = parse(value);
            this.mode = next.mode;
            if (next.hasBoxes || next.mode === "box") {
                this.boxes = next.boxes;
                this.selected = null;
            }
            this.render();
            this.save("loaded");
        }

        loadBackdrop(url) {
            if ((url || "") === this.backdrop) return;
            this.setBackdrop(url || "");
            this.record("loaded");
            if (url) this.usePictureShape(url).catch(() => {});
        }

        // Runs after every UI update, so it only compares a few values.
        refresh() {
            this.resize();
            // Loaded info can reach the textbox before its change event fires.
            const value = this.input()?.value;
            if (value !== this.seen && !this.dragging) this.load(value);
            const strokes = byId(`rgn_pane_mask_${this.tab}`)?.querySelector(".logical_image_foreground textarea")?.value || "";
            const prompt = byId(`${this.tab}_prompt`)?.querySelector("textarea")?.value || "";
            const key = `${strokes.length}|${strokes.slice(-64)}`;
            if (key !== this.strokesKey) {
                this.strokesKey = key;
                this.repaint();
            } else if (prompt !== this.promptSeen) {
                this.promptSeen = prompt;
                this.warn();
            }
        }
    }

    // Gradio reports a change up to seconds late, so look at what the textbox
    // holds now: the reported value may be older than the user's last edit.
    window.rgnLayout = (tab) => setTimeout(() => {
        const e = editors[tab];
        const value = e?.input()?.value;
        if (e && !e.dragging && value !== e.seen) e.load(value);
    });
    window.rgnBackdrop = (tab) => setTimeout(() => editors[tab]?.loadBackdrop(editors[tab].input("backdrop")?.value));

    function scan() {
        for (const tab of ["txt2img", "img2img"]) {
            if (editors[tab]) editors[tab].refresh();
            else if (byId(`rgn_tabs_${tab}`) && byId(`rgn_boxes_${tab}`)) editors[tab] = new Editor(tab);
        }
    }

    onUiLoaded(scan);
    onAfterUiUpdate(scan);
})();
