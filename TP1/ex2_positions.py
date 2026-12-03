
import torch
import plotly.express as px
from transformers import GPT2Model
from sklearn.decomposition import PCA
from pathlib import Path

# Create the output directory
output_dir = Path("/content/TP1")
output_dir.mkdir(parents=True, exist_ok=True)

# Load the pretrained GPT-2 model
print("Loading GPT-2 model...")
model = GPT2Model.from_pretrained("gpt2")
model.eval()

# Extract learned positional embeddings
position_embeddings = model.wpe.weight

print("\n=== PART 1: POSITIONAL EMBEDDINGS ===")
print("Position embeddings shape:", position_embeddings.size())
print("Embedding dimension (n_embd):", model.config.n_embd)
print("Maximum context length (n_positions):", model.config.n_positions)

# Function to visualize positional embeddings using PCA
def visualize_positions(num_positions):

    # Extract the first positions and convert them to NumPy
    positions = (
        position_embeddings[:num_positions]
        .detach()
        .cpu()
        .numpy()
    )

    # Reduce the dimensionality to 2D
    pca = PCA(n_components=2)
    reduced = pca.fit_transform(positions)

    # Calculate explained variance
    explained_variance = pca.explained_variance_ratio_.sum()

    # Create an interactive scatter plot
    fig = px.scatter(
        x=reduced[:, 0],
        y=reduced[:, 1],
        text=[str(i) for i in range(num_positions)],
        color=list(range(num_positions)),
        title=f"GPT-2 Positional Embeddings (PCA, positions 0-{num_positions - 1})",
        labels={
            "x": "PCA Component 1",
            "y": "PCA Component 2",
            "color": "Position"
        },
        color_continuous_scale="Viridis"
    )

    fig.update_traces(
        marker=dict(size=9),
        textposition="top center"
    )

    fig.update_layout(
        template="plotly_white",
        width=1100,
        height=750
    )

    # Save the interactive plot as an HTML file
    output_file = output_dir / f"positions_{num_positions}.html"
    fig.write_html(str(output_file))

    print(f"\n=== PCA VISUALIZATION: {num_positions} POSITIONS ===")
    print("Saved file:", output_file)
    print(f"Explained variance (first 2 components): {explained_variance:.4f}")
    print(f"Explained variance percentage: {explained_variance * 100:.2f}%")

# Visualize the first 50 positions
visualize_positions(50)

# Visualize the first 200 positions
visualize_positions(200)

print("\nAll visualizations generated successfully!")
