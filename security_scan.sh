echo "🔐 Running Bandit..."
bandit -r .

echo "🐳 Running Trivy..."
trivy image neuralretail:latest
