
document.addEventListener("DOMContentLoaded", function () {
    const bars = document.querySelectorAll("[data-width]");

    bars.forEach(function (bar) {
        const width = Number(bar.dataset.width);

        if (Number.isFinite(width) && width >= 0 && width <= 100) {
            bar.style.width = width + "%";
        }
    });
});
