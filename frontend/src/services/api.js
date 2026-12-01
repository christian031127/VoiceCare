const API_URL = import.meta.env.VITE_API_URL ?? "http://localhost:8000";

export async function predictCognitiveLoad(audioFile) {
  if (!(audioFile instanceof File) || audioFile.size === 0) {
    throw new Error("No audio file is available for analysis.");
  }

  const formData = new FormData();
  formData.append("file", audioFile, audioFile.name);

  const response = await fetch(`${API_URL}/predict`, {
    method: "POST",
    body: formData,
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    const errorMessage = Array.isArray(error.detail)
      ? error.detail.map((e) => e.msg).join(", ")
      : (error.detail ?? "The analysis request failed.");
    throw new Error(errorMessage);
  }
  return response.json();
}