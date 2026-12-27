import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const VIDEO_ACCEPT = ".mp4,.mkv,.mov,.webm,.avi,.m4v,.mpg,.mpeg,video/*";

function firstUiValue(message, key) {
    const value = message?.[key];
    return Array.isArray(value) ? value[0] : value;
}

function syncBatchManagerDisplay(sourceNode, framesPerBatch) {
    if (!Number.isFinite(Number(framesPerBatch))) return;
    const value = Math.trunc(Number(framesPerBatch));
    const graph = sourceNode?.graph ?? app.graph;
    if (!graph) return;

    // The actual execution value already travels through the INT link from the
    // controller. This only synchronizes VHS's visible fallback widget so the UI
    // no longer misleadingly shows an old serialized number such as 57.
    for (const node of graph._nodes ?? []) {
        if (node?.type !== "VHS_BatchManager") continue;
        const input = node.inputs?.find((i) => i.name === "frames_per_batch");
        if (!input?.link) continue;
        const link = graph.links?.[input.link];
        if (!link || link.origin_id !== sourceNode.id) continue;

        const widget = node.widgets?.find((w) => w.name === "frames_per_batch");
        if (widget) {
            const oldValue = widget.value;
            widget.value = value;
            widget.callback?.(value);
            node.onWidgetChanged?.("frames_per_batch", value, oldValue, widget);
        }
        node.title = `VHS Batch Manager — AUTO (${value} frames)`;
        node.setDirtyCanvas?.(true, true);
    }
}

function addUploadedValue(widget, value) {
    if (!widget) return;
    const values = widget.options?.values;
    if (Array.isArray(values) && !values.includes(value)) {
        values.push(value);
        values.sort((a, b) => String(a).localeCompare(String(b)));
    }
    const oldValue = widget.value;
    widget.value = value;
    widget.callback?.(value);
    return oldValue;
}

async function uploadVideo(file) {
    const body = new FormData();
    // ComfyUI's generic input upload endpoint names this multipart field "image",
    // even when the uploaded payload is a video/audio file.
    body.append("image", file, file.name);
    body.append("type", "input");

    const resp = await api.fetchApi("/upload/image", {
        method: "POST",
        body,
    });
    if (!resp.ok) {
        throw new Error(`${resp.status} ${resp.statusText}`);
    }
    return await resp.json();
}

app.registerExtension({
    name: "SeedVR2.LongVideo.Upload",

    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (!["SeedVR2LongVideoInput", "SeedVR2GPUPlan"].includes(nodeData.name)) return;

        const onExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            const result = onExecuted?.apply(this, arguments);
            const frames = firstUiValue(message, "frames_per_batch");
            syncBatchManagerDisplay(this, frames);
            if (nodeData.name === "SeedVR2GPUPlan") return result;

            const fps = firstUiValue(message, "fps");
            const actualSeconds = firstUiValue(message, "actual_chunk_seconds");

            const chunkWidget = this.widgets?.find((w) => w.name === "chunk_seconds");
            if (chunkWidget && Number.isFinite(Number(frames)) && Number.isFinite(Number(fps))) {
                this.title = `SeedVR2 Long Video — ${frames} frames @ ${Number(fps).toFixed(3)} fps (${Number(actualSeconds).toFixed(3)} s)`;
                this.setDirtyCanvas?.(true, true);
            }
            return result;
        };

        if (nodeData.name === "SeedVR2GPUPlan") return;
        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = onNodeCreated?.apply(this, arguments);
            const node = this;
            const videoWidget = node.widgets?.find((w) => w.name === "video");
            if (!videoWidget) return result;

            const fileInput = document.createElement("input");
            fileInput.type = "file";
            fileInput.accept = VIDEO_ACCEPT;
            fileInput.multiple = false;
            fileInput.style.display = "none";
            document.body.appendChild(fileInput);

            const uploadButton = node.addWidget(
                "button",
                "choose video to upload",
                "video",
                () => {
                    fileInput.value = "";
                    fileInput.click();
                },
                { serialize: false }
            );

            fileInput.addEventListener("change", async () => {
                const file = fileInput.files?.[0];
                if (!file) return;
                const originalLabel = uploadButton.name;
                uploadButton.name = "uploading video…";
                node.setDirtyCanvas?.(true, true);

                try {
                    const uploaded = await uploadVideo(file);
                    const relative = uploaded.subfolder
                        ? `${uploaded.subfolder}/${uploaded.name}`
                        : uploaded.name;
                    const oldValue = addUploadedValue(videoWidget, relative);
                    node.onWidgetChanged?.("video", relative, oldValue, videoWidget);
                    app.graph?.setDirtyCanvas?.(true, true);
                } catch (error) {
                    console.error("SeedVR2 Long Video upload failed", error);
                    alert(`Video upload failed: ${error?.message ?? error}`);
                } finally {
                    uploadButton.name = originalLabel;
                    node.setDirtyCanvas?.(true, true);
                }
            });

            const onRemoved = node.onRemoved;
            node.onRemoved = function () {
                fileInput.remove();
                return onRemoved?.apply(this, arguments);
            };

            return result;
        };
    },
});
