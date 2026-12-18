import 'dotenv/config';
import fs from 'fs';
import path from 'path';
import mongoose from 'mongoose';
import { connectDB } from '../config/db.js';
import Food from '../models/Food.js';
import { resolveDefaultFoodImage } from '../utils/foodImage.js';
import { FOOD_DETAILS } from '../data/foodDetails.js';

const foodNamesPath = path.resolve(process.cwd(), 'src/data/foodNames.json');
const aiClasses = new Set(Object.keys(JSON.parse(fs.readFileSync(foodNamesPath, 'utf-8'))));

// Nạp bảng dinh dưỡng chuẩn từ nutrition_v2.csv để đồng bộ chính xác nutritionPer100g (bao gồm fiber_g / khau_phan_gram * 100)
const csvPath = path.resolve(process.cwd(), '../ai-service/models/nutrition_v2.csv');
const csvNutritionMap = new Map();
if (fs.existsSync(csvPath)) {
  const lines = fs.readFileSync(csvPath, 'utf-8').split(/\r?\n/).filter((l) => l.trim().length > 0);
  for (let i = 1; i < lines.length; i++) {
    const cols = lines[i].split(',');
    if (cols.length < 9) continue;
    const classId = cols[0].trim();
    const standardGrams = Number(cols[2]) || 500;
    const kcal = Number(cols[3]) || 400;
    const proteinG = Number(cols[4]) || 20;
    const carbG = Number(cols[5]) || 50;
    const fatG = Number(cols[6]) || 12;
    const fiberG = Number(cols[7]) || 2;
    csvNutritionMap.set(classId, {
      standardGrams,
      nutritionPer100g: {
        kcal: Number(((kcal / standardGrams) * 100).toFixed(2)),
        protein: Number(((proteinG / standardGrams) * 100).toFixed(2)),
        carb: Number(((carbG / standardGrams) * 100).toFixed(2)),
        fat: Number(((fatG / standardGrams) * 100).toFixed(2)),
        fiber: Number(((fiberG / standardGrams) * 100).toFixed(2)),
      },
    });
  }
}

try {
  await connectDB();
  const foods = await Food.find({});
  let updated = 0;

  for (const f of foods) {
    let changed = false;
    if (f.isActive === undefined) {
      f.isActive = true;
      changed = true;
    }
    if (!f.aiClassId && aiClasses.has(f.classId)) {
      f.aiClassId = f.classId;
      changed = true;
    }
    if (!f.source) {
      f.source = aiClasses.has(f.classId) ? 'system' : 'user';
      changed = true;
    }
    if (!f.imageUrl) {
      const matchedImg = resolveDefaultFoodImage(f.aiClassId || f.classId, f.name);
      if (matchedImg) {
        f.imageUrl = matchedImg;
        changed = true;
      }
    }
    const csvInfo = csvNutritionMap.get(f.aiClassId || f.classId);
    if (csvInfo && f.source === 'system') {
      const cur = f.nutritionPer100g || {};
      const next = csvInfo.nutritionPer100g;
      if (
        cur.kcal !== next.kcal ||
        cur.protein !== next.protein ||
        cur.carb !== next.carb ||
        cur.fat !== next.fat ||
        cur.fiber !== next.fiber
      ) {
        f.nutritionPer100g = next;
        changed = true;
      }
    }
    const extra = FOOD_DETAILS[f.aiClassId || f.classId];
    if (extra) {
      if (!f.category && extra.category) {
        f.category = extra.category;
        changed = true;
      }
      if (!f.ingredients && extra.ingredients) {
        f.ingredients = extra.ingredients;
        changed = true;
      }
      if (!f.cookingMethod && extra.cookingMethod) {
        f.cookingMethod = extra.cookingMethod;
        changed = true;
      }
      if (!f.mealTime && extra.mealTime) {
        f.mealTime = extra.mealTime;
        changed = true;
      }
    }
    if (changed) {
      await f.save();
      updated++;
    }
  }
  console.log(`Migrate hoàn tất: đã cập nhật ${updated}/${foods.length} món.`);
} catch (err) {
  console.error('Lỗi migrateFoods:', err.message);
  process.exitCode = 1;
} finally {
  await mongoose.disconnect();
}
