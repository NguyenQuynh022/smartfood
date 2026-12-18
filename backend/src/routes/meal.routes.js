import { Router } from 'express';
import multer from 'multer';
import { auth } from '../middlewares/auth.js';
import * as ctrl from '../controllers/meal.controller.js';
import AppError from '../utils/AppError.js';

const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 10 * 1024 * 1024 }, // 10MB
  fileFilter: (_req, file, cb) => {
    const mime = (file.mimetype || '').toLowerCase();
    if (mime.startsWith('image/') || mime === 'application/octet-stream') {
      return cb(null, true);
    }
    return cb(new AppError(400, 'Chỉ chấp nhận tệp hình ảnh món ăn (JPEG, PNG, WEBP)'));
  },
});

function handleMealImageUpload(req, res, next) {
  upload.single('image')(req, res, (err) => {
    if (!err) return next();
    if (err instanceof multer.MulterError) {
      if (err.code === 'LIMIT_FILE_SIZE') {
        return next(new AppError(400, 'Kích thước ảnh món ăn tối đa 10MB'));
      }
      return next(new AppError(400, err.message));
    }
    return next(err);
  });
}

const router = Router();

router.use(auth); // Yêu cầu đăng nhập

router.post('/predict', handleMealImageUpload, ctrl.predict);
router.post('/save', ctrl.save);
router.post('/feedback', ctrl.submitFeedback);
router.get('/foods', ctrl.getFoods);
router.post('/foods', ctrl.addManualFood);

export default router;
