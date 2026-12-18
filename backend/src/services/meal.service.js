import fs from 'fs';
import path from 'path';
import mongoose from 'mongoose';
import Food from '../models/Food.js';
import Meal from '../models/Meal.js';
import MealItem from '../models/MealItem.js';
import AiPrediction from '../models/AiPrediction.js';
import Feedback from '../models/Feedback.js';
import { env } from '../config/env.js';
import AppError from '../utils/AppError.js';
import { invalidateStatsCache } from './adminStats.service.js';
import { resolveDefaultFoodImage, toFoodSlug } from '../utils/foodImage.js';
import { FOOD_DETAILS } from '../data/foodDetails.js';

let foodsCache = null;

export function invalidateFoodsCache() {
  foodsCache = null;
}

export async function ensureFoodsSeeded() {
  if (foodsCache && foodsCache.length > 0) return foodsCache;

  const count = await Food.countDocuments();
  if (count > 0) {
    foodsCache = await Food.find({ isActive: { $ne: false } }).lean();
    return foodsCache;
  }

  // Load and parse CSV
  const csvPath = path.resolve(process.cwd(), '../ai-service/models/nutrition_v2.csv');
  if (!fs.existsSync(csvPath)) {
    console.warn('Không tìm thấy file nutrition_v2.csv tại:', csvPath);
    return [];
  }

  const content = fs.readFileSync(csvPath, 'utf-8');
  const lines = content.split(/\r?\n/).filter((l) => l.trim().length > 0);
  const foodsToInsert = [];

  for (let i = 1; i < lines.length; i++) {
    const cols = lines[i].split(',');
    if (cols.length < 9) continue;

    const classId = cols[0].trim();
    const name = cols[1].trim();
    const standardGrams = Number(cols[2]) || 500;
    const kcal = Number(cols[3]) || 400;
    const proteinG = Number(cols[4]) || 20;
    const carbG = Number(cols[5]) || 50;
    const fatG = Number(cols[6]) || 12;
    const fiberG = Number(cols[7]) || 2;
    const kcalPer100g = Number(cols[8]) || Math.round((kcal / standardGrams) * 100);

    const smallGrams = Math.round(standardGrams * 0.75);
    const largeGrams = Math.round(standardGrams * 1.25);

    const extra = FOOD_DETAILS[classId] || {};
    foodsToInsert.push({
      classId,
      aiClassId: classId,
      name,
      category: extra.category,
      ingredients: extra.ingredients,
      cookingMethod: extra.cookingMethod,
      mealTime: extra.mealTime,
      source: 'system',
      imageUrl: resolveDefaultFoodImage(classId, name),
      nutritionPer100g: {
        kcal: Number(((kcal / standardGrams) * 100).toFixed(2)) || kcalPer100g,
        protein: Number(((proteinG / standardGrams) * 100).toFixed(2)),
        carb: Number(((carbG / standardGrams) * 100).toFixed(2)),
        fat: Number(((fatG / standardGrams) * 100).toFixed(2)),
        fiber: Number(((fiberG / standardGrams) * 100).toFixed(2)),
      },
      servingSizes: [
        { label: `Nhỏ ${smallGrams}g`, grams: smallGrams, isDefault: false },
        { label: `Vừa ${standardGrams}g`, grams: standardGrams, isDefault: true },
        { label: `Lớn ${largeGrams}g`, grams: largeGrams, isDefault: false },
      ],
      isActive: true,
    });
  }

  if (foodsToInsert.length > 0) {
    await Food.insertMany(foodsToInsert);
    console.log(`Đã nạp ${foodsToInsert.length} món ăn vào cơ sở dữ liệu MongoDB!`);
  }

  foodsCache = await Food.find({ isActive: { $ne: false } }).lean();
  return foodsCache;
}

export function calculateNutritionForGrams(food, grams) {
  const factor = grams / 100;
  const n = food.nutritionPer100g || { kcal: 100, protein: 5, carb: 15, fat: 3, fiber: 0.5 };
  return {
    kcal: Math.round(n.kcal * factor),
    protein: Number(((n.protein || 0) * factor).toFixed(1)),
    carb: Number(((n.carb || 0) * factor).toFixed(1)),
    fat: Number(((n.fat || 0) * factor).toFixed(1)),
    fiber: Number(((n.fiber || 0) * factor).toFixed(1)),
  };
}

export async function predictMealImage(
  userId,
  fileBuffer,
  mimeType = 'image/jpeg',
  fileName = 'upload.jpg',
  sameDish = false
) {
  await ensureFoodsSeeded();
  const allFoods = await Food.find({ isActive: { $ne: false } }).lean();
  // Ánh xạ đồng thời cả classId và aiClassId để Admin đổi tên/quản lý món vẫn luôn khớp 100% với 30 lớp AI
  const foodMap = new Map();
  for (const f of allFoods) {
    if (f.classId) foodMap.set(f.classId, f);
    if (f.aiClassId) foodMap.set(f.aiClassId, f);
  }

  let aiResult = null;
  let aiOnline = false;
  const startTime = Date.now();
  const AI_TIMEOUT_MS = Number(process.env.AI_TIMEOUT_MS || 25000);

  try {
    const formData = new FormData();
    const blob = new Blob([fileBuffer], { type: mimeType });
    formData.append('file', blob, fileName);

    const query = sameDish ? '?same_dish=true' : '';
    const aiRes = await fetch(`${env.aiUrl.replace(/\/+$/, '')}/analyze${query}`, {
      method: 'POST',
      body: formData,
      signal: AbortSignal.timeout(AI_TIMEOUT_MS),
    });

    if (aiRes.ok) {
      aiResult = await aiRes.json();
      aiOnline = true;
    } else {
      const errText = await aiRes.text().catch(() => '');
      console.warn(`AI Service responded with HTTP ${aiRes.status}:`, errText.slice(0, 200));
    }
  } catch (err) {
    console.warn('Không kết nối được tới AI Service (Port 8000):', err.message);
  }

  if (!aiOnline || !aiResult) {
    throw new AppError(
      503,
      'Dịch vụ nhận diện AI (3 Models • Port 8000) hiện chưa khởi động hoặc đang bận. Vui lòng bật AI Service và thử lại.'
    );
  }

  const inferenceMs = aiResult?.inferenceMs ?? (Date.now() - startTime);
  const bowlCount = aiResult?.count !== undefined ? aiResult.count : (aiResult?.items?.length || 1);
  const detected = Boolean(aiResult?.detected);

  // Xử lý từng phần ăn / tô phát hiện bởi Model 1 (detect_to_mon.pt)
  const aiItems = Array.isArray(aiResult.items) ? aiResult.items : [];
  const formattedItems = [];

  for (const it of aiItems) {
    const rawCands = Array.isArray(it.candidates) ? it.candidates : [];
    const candsList = [];

    for (const c of rawCands) {
      const food = foodMap.get(c.classId);
      if (!food) continue;

      const k = Number.isFinite(Number(c.k)) && Number(c.k) > 0 ? Number(c.k) : 1.0;
      const stdGrams = food.servingSizes?.find((s) => s.isDefault)?.grams || 500;
      // Khẩu phần ước lượng trực tiếp từ Model 3 (PortionNet) nhân với khẩu phần chuẩn trong DB
      const aiGrams = c.grams ? Math.round(Number(c.grams)) : Math.max(1, Math.round(stdGrams * k));
      const smallGrams = Math.max(1, Math.round(stdGrams * 0.75));
      const largeGrams = Math.max(1, Math.round(stdGrams * 1.25));

      // Tính toán đồng bộ theo dữ liệu dinh dưỡng mới nhất của món ăn trong MongoDB
      const aiNutrition = calculateNutritionForGrams(food, aiGrams);

      const portions = [
        {
          label: 'Nhỏ',
          grams: smallGrams,
          kValue: 0.75,
          isDefault: false,
          isAiEstimated: false,
          ...calculateNutritionForGrams(food, smallGrams),
        },
        {
          label: 'Vừa',
          grams: aiGrams,
          kValue: Number(k.toFixed(3)),
          isDefault: true,
          isAiEstimated: c.method === 'ai',
          ...aiNutrition,
        },
        {
          label: 'Lớn',
          grams: largeGrams,
          kValue: 1.25,
          isDefault: false,
          isAiEstimated: false,
          ...calculateNutritionForGrams(food, largeGrams),
        },
      ];

      candsList.push({
        foodId: food._id,
        classId: food.aiClassId || food.classId,
        name: food.name,
        confidence: Math.round((Number(c.confidence) <= 1 ? Number(c.confidence) * 100 : Number(c.confidence))),
        kValue: Number(k.toFixed(3)),
        aiEstimatedGrams: aiGrams,
        aiMethod: c.method || 'standard',
        isCalibrated: Boolean(c.isCalibrated),
        portions,
      });
    }

    if (candsList.length > 0) {
      formattedItems.push({
        index: formattedItems.length + 1,
        box: it.box || null,
        candidates: candsList,
      });
    }
  }

  if (formattedItems.length === 0) {
    throw new AppError(422, 'Không nhận diện được món ăn phù hợp từ bức ảnh này. Vui lòng chụp rõ món ăn hơn.');
  }

  // Tính tổng toàn bộ các tô/phần ăn trong ảnh theo ứng viên Top-1 của từng phần
  const computedTotal = formattedItems.reduce(
    (acc, item) => {
      const top = item.candidates[0];
      const defPortion = top?.portions?.find((p) => p.isDefault) || top?.portions?.[1] || top?.portions?.[0];
      if (defPortion) {
        acc.grams += defPortion.grams || 0;
        acc.kcal += defPortion.kcal || 0;
        acc.protein = Number((acc.protein + (defPortion.protein || 0)).toFixed(1));
        acc.carb = Number((acc.carb + (defPortion.carb || 0)).toFixed(1));
        acc.fat = Number((acc.fat + (defPortion.fat || 0)).toFixed(1));
        acc.fiber = Number((acc.fiber + (defPortion.fiber || 0)).toFixed(1));
      }
      return acc;
    },
    { grams: 0, kcal: 0, protein: 0, carb: 0, fat: 0, fiber: 0 }
  );

  const primaryCandidates = formattedItems[0]?.candidates || [];

  // Lưu AiPrediction vào MongoDB với thông tin đầy đủ của cả 3 models
  const prediction = await AiPrediction.create({
    userId,
    modelVersion: 'YOLOv8-Detector(Model 1) + FoodCls-30(Model 2) + PortionNet-EffB0(Model 3)',
    bowlCount,
    detected,
    top3: primaryCandidates.slice(0, 3).map((c) => ({
      classId: c.classId,
      confidence: c.confidence,
      k: c.kValue,
      grams: c.aiEstimatedGrams,
    })),
    inferenceMs,
    rawAiData: aiResult,
    status: 'pending',
  });

  return {
    predictionId: prediction._id,
    inferenceMs,
    bowlCount,
    detected,
    items: formattedItems,
    candidates: primaryCandidates,
    total: computedTotal,
  };
}

export async function saveMeal(userId, mealData) {
  const {
    mealType = 'lunch',
    predictionId,
    imageUrl,
    items: batchItems,
  } = mealData ?? {};

  let prediction = null;
  if (predictionId) {
    if (!mongoose.isValidObjectId(predictionId)) {
      throw new AppError(400, 'ID dự đoán không hợp lệ');
    }
    prediction = await AiPrediction.findOne({ _id: predictionId, userId }).select('_id top3').lean();
  }

  // Hỗ trợ lưu nhiều tô/phần ăn trong cùng 1 bữa (từ Model 1 multi-bowl) hoặc lưu 1 món đơn lẻ (tương thích ngược)
  const rawList = Array.isArray(batchItems) && batchItems.length > 0 ? batchItems : [mealData];

  const preparedItems = [];
  const totals = { kcal: 0, protein: 0, carb: 0, fat: 0, fiber: 0 };

  for (const entry of rawList) {
    const {
      foodId,
      foodName,
      portionLabel,
      portionGrams,
      predictedClass,
      imageUrl: itemImgUrl,
      nutrition,
    } = entry ?? {};

    if (!foodName || !nutrition || Number(nutrition.kcal) <= 0) {
      throw new AppError(400, 'Thiếu thông tin món ăn hoặc dinh dưỡng');
    }

    let validFood = null;
    if (foodId) {
      if (!mongoose.isValidObjectId(foodId)) {
        throw new AppError(400, 'ID món ăn không hợp lệ');
      }
      validFood = await Food.findById(foodId).select('_id classId aiClassId name').lean();
    }

    const refAiClass =
      (typeof predictedClass === 'string' && predictedClass.trim()) ||
      prediction?.top3?.[0]?.classId ||
      null;

    const isCorrected = Boolean(
      prediction &&
        refAiClass &&
        validFood &&
        validFood.classId !== refAiClass &&
        validFood.aiClassId !== refAiClass
    );

    const normNut = {
      kcal: Math.round(Number(nutrition.kcal) || 0),
      protein: Number((Number(nutrition.protein) || 0).toFixed(1)),
      carb: Number((Number(nutrition.carb) || 0).toFixed(1)),
      fat: Number((Number(nutrition.fat) || 0).toFixed(1)),
      fiber: Number((Number(nutrition.fiber) || 0).toFixed(1)),
    };

    totals.kcal += normNut.kcal;
    totals.protein = Number((totals.protein + normNut.protein).toFixed(1));
    totals.carb = Number((totals.carb + normNut.carb).toFixed(1));
    totals.fat = Number((totals.fat + normNut.fat).toFixed(1));
    totals.fiber = Number((totals.fiber + normNut.fiber).toFixed(1));

    preparedItems.push({
      foodId: validFood?._id || foodId || null,
      foodName: String(foodName).trim(),
      imageUrl: itemImgUrl || imageUrl || null,
      portionLabel: portionLabel || `${portionGrams}g`,
      portionGrams: Math.max(1, Number(portionGrams) || 500),
      nutrition: normNut,
      isCorrected,
    });
  }

  // Gộp ghi chú tên các món ăn trực quan (VD: "Phở, Gỏi cuốn" hoặc "Bánh bèo x2")
  const countByName = new Map();
  for (const it of preparedItems) {
    countByName.set(it.foodName, (countByName.get(it.foodName) || 0) + 1);
  }
  const noteTitle = Array.from(countByName.entries())
    .map(([n, c]) => (c > 1 ? `${n} (x${c})` : n))
    .join(', ');

  // 1. Tạo bản ghi Meal
  const meal = await Meal.create({
    userId,
    mealType,
    eatenAt: new Date(),
    note: noteTitle,
    totals,
  });

  // 2. Tạo danh sách bản ghi MealItem
  const createdItems = await MealItem.insertMany(
    preparedItems.map((it) => ({
      mealId: meal._id,
      userId,
      foodId: it.foodId,
      foodName: it.foodName,
      predictionId: prediction?._id || null,
      imageUrl: it.imageUrl,
      portionLabel: it.portionLabel,
      portionGrams: it.portionGrams,
      nutrition: it.nutrition,
      isCorrected: it.isCorrected,
    }))
  );

  // 3. Cập nhật AiPrediction nếu có
  if (prediction) {
    await AiPrediction.findByIdAndUpdate(prediction._id, { status: 'confirmed' });
  }

  invalidateStatsCache();

  return { meal, mealItem: createdItems[0], mealItems: createdItems };
}

export async function createFeedback(userId, payload) {
  const { predictionId, correctFoodId, predictedClass, comment } = payload ?? {};

  if (!mongoose.isValidObjectId(predictionId)) {
    throw new AppError(400, 'ID dự đoán không hợp lệ');
  }
  if (!mongoose.isValidObjectId(correctFoodId)) {
    throw new AppError(400, 'Vui lòng chọn món ăn đúng');
  }

  const [prediction, correctFood] = await Promise.all([
    AiPrediction.findById(predictionId).select('_id userId top3').lean(),
    Food.findOne({ _id: correctFoodId, isActive: { $ne: false } }).select('_id name classId aiClassId').lean(),
  ]);

  if (!prediction) {
    throw new AppError(404, 'Không tìm thấy bản ghi dự đoán AI');
  }
  if (String(prediction.userId) !== String(userId)) {
    throw new AppError(403, 'Không có quyền gửi góp ý cho dự đoán này');
  }
  if (!correctFood) {
    throw new AppError(404, 'Không tìm thấy món ăn đã chọn');
  }

  let cleanComment;
  if (comment !== undefined && comment !== null) {
    if (typeof comment !== 'string') throw new AppError(400, 'Nội dung góp ý không hợp lệ');
    const trimmed = comment.trim();
    if (trimmed.length > 500) throw new AppError(400, 'Góp ý tối đa 500 ký tự');
    if (trimmed) cleanComment = trimmed;
  }

  const cleanPredictedClass =
    typeof predictedClass === 'string' && predictedClass.trim()
      ? predictedClass.trim().slice(0, 100)
      : prediction.top3?.[0]?.classId || '';

  const existingPending = await Feedback.findOne({
    predictionId: prediction._id,
    userId,
    status: { $ne: 'resolved' },
  });

  let feedback;
  if (existingPending) {
    existingPending.correctFoodId = correctFood._id;
    existingPending.predictedClass = cleanPredictedClass;
    existingPending.comment = cleanComment;
    existingPending.status = 'pending';
    feedback = await existingPending.save();
  } else {
    feedback = await Feedback.create({
      predictionId: prediction._id,
      userId,
      predictedClass: cleanPredictedClass,
      correctFoodId: correctFood._id,
      comment: cleanComment,
      status: 'pending',
    });
  }

  invalidateStatsCache();

  return feedback;
}

export async function getAllFoods() {
  await ensureFoodsSeeded();
  const foods = await Food.find({ isActive: { $ne: false } }).sort({ name: 1 }).lean();
  return foods.map((f) => {
    const extra = FOOD_DETAILS[f.aiClassId || f.classId] || {};
    return {
      ...f,
      category: f.category || extra.category,
      ingredients: f.ingredients || extra.ingredients,
      cookingMethod: f.cookingMethod || extra.cookingMethod,
      mealTime: f.mealTime || extra.mealTime,
      imageUrl: f.imageUrl || resolveDefaultFoodImage(f.aiClassId || f.classId, f.name),
    };
  });
}

export async function createUserFood(userId, payload = {}) {
  const name = typeof payload.name === 'string' ? payload.name.trim() : '';
  if (!name) throw new AppError(400, 'Vui lòng nhập tên món ăn');

  const servingGrams = Math.max(10, Math.min(5000, Math.round(Number(payload.servingGrams) || 100)));
  const rawNut = payload.nutritionPer100g || {};
  const kcal = Number(rawNut.kcal);
  if (!Number.isFinite(kcal) || kcal <= 0 || kcal > 5000) {
    throw new AppError(400, 'Lượng calo không hợp lệ');
  }

  const slugBase = toFoodSlug(name) || 'mon-tu-them';
  const classId = `user_${slugBase}_${Date.now().toString(36)}`;
  const small = Math.round(servingGrams * 0.75);
  const large = Math.round(servingGrams * 1.25);

  const created = await Food.create({
    classId,
    name,
    source: 'user',
    ingredients: typeof payload.ingredients === 'string' ? payload.ingredients.trim() : undefined,
    cookingMethod: typeof payload.cookingMethod === 'string' ? payload.cookingMethod.trim() : undefined,
    mealTime: typeof payload.mealTime === 'string' ? payload.mealTime.trim() : undefined,
    imageUrl: resolveDefaultFoodImage('', name),
    nutritionPer100g: {
      kcal: Math.round(kcal),
      protein: Number(rawNut.protein) || 0,
      carb: Number(rawNut.carb) || 0,
      fat: Number(rawNut.fat) || 0,
      fiber: Number(rawNut.fiber) || 0,
    },
    servingSizes: [
      { label: `Nhỏ ${small}g`, grams: small, isDefault: false },
      { label: `Vừa ${servingGrams}g`, grams: servingGrams, isDefault: true },
      { label: `Lớn ${large}g`, grams: large, isDefault: false },
    ],
    isActive: true,
  });

  invalidateFoodsCache();
  return created;
}
