/**
 * CyberSanskar - Moderation Middleware for Node.js / Express
 * 
 * Drop this into your Express backend.
 * Calls the Python moderation microservice before publishing any post.
 * 
 * Usage in your post route:
 *   router.post('/posts', authenticate, moderateContent, createPost)
 */

const axios = require('axios');
const FormData = require('form-data');
const fs = require('fs');

const MODERATION_API = process.env.MODERATION_API_URL || 'http://localhost:5001';

/**
 * Moderate plain text content (for text posts).
 * @param {string} text
 * @returns {Promise<object>} moderation result
 */
async function moderateText(text) {
  const response = await axios.post(`${MODERATION_API}/moderate`, { text });
  return response.data;
}

/**
 * Moderate an uploaded file (audio, video, image, pdf).
 * @param {string} filepath - local path to temp file
 * @param {string} originalname - original filename
 * @returns {Promise<object>} moderation result
 */
async function moderateFile(filepath, originalname) {
  const form = new FormData();
  form.append('file', fs.createReadStream(filepath), { filename: originalname });

  const response = await axios.post(`${MODERATION_API}/moderate-file`, form, {
    headers: form.getHeaders(),
    maxContentLength: Infinity,
    maxBodyLength: Infinity,
  });
  return response.data;
}

/**
 * Express middleware — runs before createPost controller.
 * Reads req.body.content (text) or req.file (uploaded file).
 * 
 * Sets req.moderation = { verdict, message, layer1, layer2 }
 * 
 * Blocks the request if verdict is 'blocked' or 'rejected'.
 * Flags for admin queue if verdict is 'admin_queue'.
 * Passes through if verdict is 'approved'.
 */
async function moderateContent(req, res, next) {
  try {
    let result;

    if (req.file) {
      // File upload (audio, video, image, pdf)
      result = await moderateFile(req.file.path, req.file.originalname);
    } else if (req.body.content) {
      // Plain text post
      result = await moderateText(req.body.content);
    } else {
      return next(); // No content to moderate
    }

    req.moderation = result;

    // ── Act on verdict ──────────────────────────────────────────────────
    if (result.verdict === 'blocked' || result.verdict === 'rejected') {
      return res.status(422).json({
        success: false,
        error: 'Content policy violation',
        reason: result.message,
        layer: result.layer_stopped,
        flags: result.layer1?.flags || null,
      });
    }

    if (result.verdict === 'admin_queue') {
      // Allow saving to DB but mark as pending admin review
      req.body.moderationStatus = 'pending_review';
      req.body.moderationScore  = result.layer2?.score || null;
    } else {
      // verdict === 'approved'
      req.body.moderationStatus = 'approved';
      req.body.moderationScore  = result.layer2?.score || 0;
    }

    next();

  } catch (err) {
    // If moderation service is down, log and allow through (fail open)
    // Change to fail closed for stricter platforms
    console.error('[Moderation] Service error:', err.message);
    req.body.moderationStatus = 'not_checked';
    next();
  }
}

module.exports = { moderateText, moderateFile, moderateContent };
