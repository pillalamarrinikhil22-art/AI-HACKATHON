const form = document.querySelector("form");
const loading = document.getElementById("loading");

form.addEventListener("submit", () => {
    loading.style.display = "block";
});