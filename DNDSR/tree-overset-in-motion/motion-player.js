// Every video in a figure contains the same saved physical steps, in order.
for (const figure of document.querySelectorAll("figure.motion-film")) {
    const videos = [...figure.querySelectorAll("video")];
    const { fps, stride, end, poster, marks } = figure.dataset;
    const last = Math.ceil(end / stride) - 1;
    let active = videos[0];
    let pending = null;
    let preview = true;

    const controls = document.createElement("div");
    controls.className = "motion-controls";
    const readout = document.createElement("span");
    readout.className = "motion-position";
    const actions = document.createElement("div");
    actions.className = "motion-actions";
    const button = (parent, label, run) => {
        const b = document.createElement("button");
        b.type = "button";
        b.textContent = label;
        b.addEventListener("click", run);
        parent.append(b);
        return b;
    };

    // Frame zero is the first saved state. The last interval can be shorter.
    const frameAt = step => Math.ceil(step / stride) - 1;
    const stepAt = frame => Math.min(+end, (frame + 1) * stride);
    const frame = () => pending ?? Math.min(last, Math.floor(active.currentTime * fps + 1e-6));
    function update() {
        const step = preview ? +poster : stepAt(frame());
        readout.textContent = (preview ? "Preview · " : "") + "Step " + step.toLocaleString("en-US");
        for (const b of actions.children) b.classList.toggle("at-mark", +b.dataset.step === step);
    }

    function seek(index) {
        active.pause();
        preview = false;
        pending = index;
        // Seek inside the saved frame, away from timestamp rounding at its edge.
        if (active.readyState) active.currentTime = (index + 0.5) / fps;
        else active.preload = "auto";
        update();
    }

    const switches = [];
    for (const video of videos) {
        video.hidden = video !== active;
        video.addEventListener("loadedmetadata", () => {
            if (video === active && pending !== null) seek(pending);
        });
        video.addEventListener("seeked", () => {
            if (video !== active) return;
            pending = null;
            update();
        });
        // A user can rewind to time zero. That shows frame zero, not the poster.
        for (const event of ["play", "seeking"]) video.addEventListener(event, () => {
            if (video !== active) return;
            preview = false;
            update();
        });
        for (const event of ["timeupdate", "pause"]) video.addEventListener(event, update);
        if (videos.length < 2) continue;
        const b = button(controls, video.dataset.label, () => {
            if (video === active) return;
            const target = preview ? frameAt(poster) : frame();
            active.pause();
            active.hidden = true;
            active = video;
            active.hidden = false;
            for (const toggle of switches) toggle.setAttribute("aria-pressed", toggle === b);
            seek(target);
        });
        b.setAttribute("aria-pressed", video === active);
        switches.push(b);
    }
    for (const mark of marks.split("|")) {
        const [step, ...label] = mark.split(" ");
        const jump = button(actions, label.join(" "), () => seek(frameAt(step)));
        jump.dataset.step = step;
        jump.title = "Show step " + step;
    }
    controls.append(readout);
    figure.prepend(controls);
    figure.querySelector("figcaption").before(actions);
    update();
}
