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
