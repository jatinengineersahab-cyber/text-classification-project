# Deployment Guide

## Hugging Face Spaces Deployment

This guide will help you deploy the Topic Classification API to Hugging Face Spaces.

### Prerequisites

- Hugging Face account (free at https://huggingface.co)
- Trained model files (complete the training notebooks first)
- Git installed on your machine

### Step 1: Create Hugging Face Account

1. Go to https://huggingface.co
2. Click "Sign Up" and create an account
3. Verify your email address

### Step 2: Create a New Space

1. Log in to your Hugging Face account
2. Click on "Spaces" in the top navigation
3. Click "Create new Space"
4. Fill in the form:
   - **Space name**: Choose a unique name (e.g., `topic-classification-api`)
   - **License**: Choose your preferred license (e.g., MIT)
   - **Space SDK**: Select "Docker"
   - **Hardware**: Select "CPU Basic" (free tier)
5. Click "Create Space"

### Step 3: Prepare Files for Deployment

Create a deployment directory with only the necessary files:

```bash
# Create deployment directory
mkdir deployment
cd deployment

# Copy necessary files
cp ../app.py .
cp -r ../src .
cp -r ../models .
cp ../requirements.txt .
cp ../Dockerfile .
cp ../README.md .
```

**Required files:**
- `app.py` - Entry point for Hugging Face Spaces
- `src/` - Source code directory
- `models/` - Trained model and tokenizer
- `requirements.txt` - Python dependencies
- `Dockerfile` - Container configuration
- `README.md` - Project documentation

**Optional files:**
- `.dockerignore` - Files to exclude from Docker image

### Step 4: Initialize Git Repository

```bash
# Initialize git repository
git init

# Add all files
git add .

# Commit changes
git commit -m "Initial commit for deployment"
```

### Step 5: Connect to Hugging Face Space

```bash
# Add Hugging Face as remote
git remote add origin https://huggingface.co/spaces/YOUR_USERNAME/YOUR_SPACE_NAME

# Replace YOUR_USERNAME and YOUR_SPACE_NAME with your actual values
```

### Step 6: Push to Hugging Face

```bash
# Push to Hugging Face
git push -u origin main
```

You may be asked to authenticate. Use your Hugging Face username and password (or access token).

### Step 7: Monitor Deployment

1. Go to your Space page on Hugging Face
2. You'll see the deployment status in the "Logs" tab
3. Wait for the build to complete (may take 5-15 minutes)
4. Once deployed, you'll see a green "Running" status

### Step 8: Test Your Deployed API

Your API will be available at: `https://YOUR_USERNAME-YOUR_SPACE_NAME.hf.space`

Test it using curl:

```bash
# Test health endpoint
curl https://YOUR_USERNAME-YOUR_SPACE_NAME.hf.space/health

# Test prediction endpoint
curl -X POST https://YOUR_USERNAME-YOUR_SPACE_NAME.hf.space/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "The basketball team won the game."}'
```

### Step 9: Access API Documentation

Your interactive API documentation will be available at:
- Swagger UI: `https://YOUR_USERNAME-YOUR_SPACE_NAME.hf.space/docs`
- ReDoc: `https://YOUR_USERNAME-YOUR_SPACE_NAME.hf.space/redoc`

## Troubleshooting

### Build Fails

If the build fails:
1. Check the "Logs" tab for error messages
2. Common issues:
   - Missing files in deployment directory
   - Incorrect file paths in `app.py`
   - Memory limits (try reducing batch size)
   - Network issues during dependency installation

### Model Loading Fails

If the model fails to load:
1. Ensure `models/` directory contains the trained model files
2. Check that the tokenizer files are present
3. The API will fall back to demo mode if model files are missing

### API Returns 503 Service Unavailable

If you get 503 errors:
1. Check if the model is loaded correctly
2. Review the logs for loading errors
3. The API includes a demo mode fallback for testing

### Memory Issues

If you encounter memory issues:
1. The free tier has 16GB RAM (usually sufficient)
2. Consider reducing the number of workers in uvicorn
3. Use the CPU basic tier (free) instead of GPU

## Alternative Deployment Options

### Render

1. Create account at https://render.com
2. Create new "Web Service"
3. Connect your GitHub repository
4. Configure build settings:
   - Build command: `pip install -r requirements.txt`
   - Start command: `uvicorn src.api.main:app --host 0.0.0.0 --port $PORT`
5. Deploy

### Railway

1. Create account at https://railway.app
2. Create new project
3. Add GitHub repository
4. Configure service settings
5. Deploy

### Local Deployment

For local testing:

```bash
# Using docker-compose
docker-compose up

# Or using Docker directly
docker build -t text-classification-api .
docker run -p 8000:8000 text-classification-api

# Or run directly
uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
```

## Performance Optimization

### Reduce Model Size

If deployment is slow:
1. Use model quantization
2. Consider using a smaller model variant
3. Remove unnecessary files from deployment

### Caching

Enable response caching for identical requests:
- Add Redis or similar caching layer
- Cache predictions for common texts
- Implement TTL for cache entries

### Load Balancing

For high traffic:
1. Use multiple instances
2. Implement load balancing
3. Consider upgrading to paid tiers

## Security Considerations

### API Keys

- Add API key authentication for production
- Use environment variables for sensitive data
- Implement rate limiting

### Input Validation

- The API already includes input validation
- Consider adding additional sanitization
- Limit request sizes to prevent abuse

### HTTPS

- Hugging Face Spaces provides HTTPS automatically
- For other platforms, configure SSL certificates
- Use reverse proxy (nginx) for additional security

## Monitoring and Logging

### Health Checks

The API includes a `/health` endpoint. Set up automated health checks:
- Use UptimeRobot or similar services
- Configure alerts for downtime
- Monitor response times

### Logging

Enable logging for production:
- Log prediction requests and errors
- Monitor model performance
- Track usage statistics

### Analytics

Consider adding:
- Request counting
- Performance metrics
- Error tracking (Sentry, etc.)

## Cost Considerations

### Hugging Face Spaces (Free Tier)

- **Cost**: Free
- **Hardware**: CPU Basic (~16GB RAM)
- **Limitations**: Limited compute, public access only
- **Suitable for**: Learning, demos, small projects

### Paid Options

- **Hugging Face Spaces Pro**: Better hardware, private spaces
- **Render/Railway**: More flexible, paid tiers available
- **AWS/GCP/Azure**: Full control, pay-as-you-go

## Next Steps

After successful deployment:

1. **Monitor performance**: Track response times and error rates
2. **Gather feedback**: Collect user feedback on predictions
3. **Model updates**: Plan for model retraining and updates
4. **Scale as needed**: Upgrade resources based on usage
5. **Documentation**: Keep API documentation up to date

## Support

For issues specific to:
- **Hugging Face Spaces**: Check their documentation and community forums
- **This project**: Review the code and open an issue on GitHub
- **Deployment platforms**: Consult platform-specific documentation
