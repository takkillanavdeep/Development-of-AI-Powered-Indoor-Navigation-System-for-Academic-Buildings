
function showRoute() {
    const start = document.getElementById("start").value;
    const destination = document.getElementById("destination").value;
    const floor = document.getElementById("floor").value;

    if (start === destination) {
        alert("Starting location and destination are the same!");
        return;
    }

    document.getElementById("routeSummary").textContent =
        "From Room " + start +
        " to Room " + destination +
        " | " + floor;

    document.getElementById("destinationScreen")
        .classList.add("hidden");

    document.getElementById("routeScreen")
        .classList.remove("hidden");
}

function goBack() {
    document.getElementById("routeScreen")
        .classList.add("hidden");

    document.getElementById("destinationScreen")
        .classList.remove("hidden");
}
