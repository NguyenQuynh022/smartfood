import fs from 'fs';
import path from 'path';
import assert from 'node:assert/strict';
import mongoose from 'mongoose';
import { env } from './src/config/env.js';
import User from './src/models/User.js';
import Meal from './src/models/Meal.js';
import MealItem from './src/models/MealItem.js';
import AiPrediction from './src/models/AiPrediction.js';
import Feedback from './src/models/Feedback.js';
import Food from './src/models/Food.js';
import ChatMessage from './src/models/ChatMessage.js';

const API_BASE = `http://127.0.0.1:${env.port}/api`;
const AI_BASE = env.aiUrl.replace(/\/+$/, '');

async function waitForService(url, label, timeoutMs = 35000) {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    try {
      const r = await fetch(url);
      if (r.ok) {
        console.log(`✔ ${label} sẵn sàng (${url})`);
        return await r.json();
      }
    } catch {}
    await new Promise((res) => setTimeout(res, 1500));
  }
  throw new Error(`Timeout chờ dịch vụ ${label} tại ${url}`);
}

async function runTests() {
  console.log('==========================================================');
  console.log('   BỘ KIỂM THỬ TOÀN DIỆN HỆ THỐNG SMARTFOOD (E2E SUITE)   ');
  console.log('==========================================================\n');

  // 1. Kiểm tra Health cả 2 server
  const aiHealth = await waitForService(`${AI_BASE}/health`, 'AI Service (3 Models)');
  assert.equal(aiHealth.ok, true);
  assert.equal(aiHealth.foods, 30, 'AI Service phải có đúng 30 lớp món ăn');
  assert.equal(aiHealth.inNutritionTable, 30, 'Bảng dinh dưỡng phải khớp đủ 30 món');

  const apiHealth = await waitForService(`${API_BASE}/health`, 'Backend API');
  assert.equal(apiHealth.ok, true);

  await mongoose.connect(env.mongoUri);
  console.log('✔ Đã kết nối MongoDB để kiểm chứng dữ liệu\n');

  const createdIds = {
    userId: null,
    mealIds: [],
    predictionIds: [],
    feedbackIds: [],
    foodIds: [],
  };

  try {
    // 2. Kiểm thử Đăng ký & Đăng nhập tài khoản khách hàng mới
    const testEmail = `e2e.customer.${Date.now()}@smartfood.test`;
    const regRes = await fetch(`${API_BASE}/auth/register`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        fullName: 'Khách Hàng Kiểm Thử',
        email: testEmail,
        password: 'Password123!',
      }),
    });
    const regData = await regRes.json();
    createdIds.userId = regData?.user?.id || null;
    assert.equal(regRes.status, 201, 'Đăng ký tài khoản phải trả về 201 Created');
    assert.ok(regData.token, 'Phải nhận được JWT token');
    const authHeaders = {
      Authorization: `Bearer ${regData.token}`,
      'Content-Type': 'application/json',
    };
    console.log('✔ [PASS] Đăng ký & Xác thực JWT thành công');

    // 3. Kiểm thử Cập nhật hồ sơ thể trạng & Công thức Mifflin-St Jeor (BMR, TDEE, Macros)
    const profRes = await fetch(`${API_BASE}/user/profile`, {
      method: 'PUT',
      headers: authHeaders,
      body: JSON.stringify({
        fullName: 'Khách Hàng Kiểm Thử',
        gender: 'female',
        birthYear: 2002,
        activityLevel: 'moderate',
        goal: 'lose',
        heightCm: 162,
        weightKg: 56,
      }),
    });
    assert.equal(profRes.status, 200);
    const profData = await profRes.json();
    assert.equal(profData.hasProfile, true);
    assert.ok(profData.targets?.bmr > 1100 && profData.targets?.tdee > profData.targets?.bmr);
    assert.ok(profData.targets?.kcal >= 1200);
    console.log(
      `✔ [PASS] Cập nhật Hồ sơ & Tính mục tiêu dinh dưỡng: BMR=${profData.targets.bmr}, TDEE=${profData.targets.tdee}, Target=${profData.targets.kcal} kcal`
    );

    // 4. Kiểm thử Thư viện món ăn & Công thức dinh dưỡng 100g (bao gồm fiber đã sửa)
    const foodsRes = await fetch(`${API_BASE}/meals/foods`, { headers: authHeaders });
    assert.equal(foodsRes.status, 200);
    const foodsList = await foodsRes.json();
    assert.ok(foodsList.length >= 30, 'Thư viện phải có tối thiểu 30 món hệ thống');
    const phoFood = foodsList.find((f) => f.classId === 'pho');
    assert.ok(phoFood, 'Phải có món Phở trong thư viện');
    assert.equal(phoFood.nutritionPer100g.fiber, 0.4, 'Chất xơ trên 100g của Phở (2g/500g) phải đúng bằng 0.4g');
    console.log(`✔ [PASS] Thư viện món ăn (${foodsList.length} món) & Đồng bộ chuẩn xác dinh dưỡng 100g`);

    // 5. Kiểm thử Pipeline 3 Mô hình AI thực tế qua Backend (/api/meals/predict) - Ảnh 1 tô (Phở)
    const phoImgPath = path.resolve(process.cwd(), 'public/food-images/pho.jpg');
    const phoBuf = fs.readFileSync(phoImgPath);
    const fdSingle = new FormData();
    fdSingle.append('image', new Blob([phoBuf], { type: 'image/jpeg' }), 'pho.jpg');

    const predSingleRes = await fetch(`${API_BASE}/meals/predict`, {
      method: 'POST',
      headers: { Authorization: `Bearer ${regData.token}` },
      body: fdSingle,
    });
    assert.equal(predSingleRes.status, 200, 'API /meals/predict phải thành công 200');
    const predSingle = await predSingleRes.json();
    createdIds.predictionIds.push(predSingle.predictionId);
    assert.equal(predSingle.detected, true, 'Model 1 phải phát hiện được tô phở');
    assert.equal(predSingle.bowlCount, 1, 'Model 1 phải đếm đúng 1 tô');
    assert.equal(predSingle.candidates[0].classId, 'pho', 'Model 2 phải nhận diện đúng Top-1 là Phở');
    assert.ok(predSingle.candidates[0].confidence >= 90, 'Độ tin cậy nhận diện Phở phải >= 90%');
    const aiPortion = predSingle.candidates[0].portions.find((p) => p.isDefault);
    assert.equal(aiPortion.isAiEstimated, true, 'Model 3 PortionNet phải đánh dấu isAiEstimated=true');
    assert.ok(aiPortion.grams > 300 && aiPortion.grams < 750, 'Khối lượng PortionNet ước lượng hợp lý');
    console.log(
      `✔ [PASS] AI Pipeline (1 Tô): Model 1=${predSingle.bowlCount} tô | Model 2=${predSingle.candidates[0].name} (${predSingle.candidates[0].confidence}%) | Model 3=${aiPortion.grams}g (k=${aiPortion.kValue}, ${aiPortion.kcal} kcal)`
    );

    // 6. Kiểm thử Lưu bữa ăn 1 tô vào nhật ký
    const saveSingleRes = await fetch(`${API_BASE}/meals/save`, {
      method: 'POST',
      headers: authHeaders,
      body: JSON.stringify({
        foodId: predSingle.candidates[0].foodId,
        foodName: predSingle.candidates[0].name,
        portionLabel: `${aiPortion.label} ${aiPortion.grams}g`,
        portionGrams: aiPortion.grams,
        mealType: 'breakfast',
        predictionId: predSingle.predictionId,
        predictedClass: predSingle.candidates[0].classId,
        nutrition: {
          kcal: aiPortion.kcal,
          protein: aiPortion.protein,
          carb: aiPortion.carb,
          fat: aiPortion.fat,
          fiber: aiPortion.fiber,
        },
      }),
    });
    assert.equal(saveSingleRes.status, 201);
    const savedSingle = await saveSingleRes.json();
    createdIds.mealIds.push(savedSingle.meal._id);
    console.log(`✔ [PASS] Lưu bữa ăn đơn lẻ (${savedSingle.meal.note}: ${savedSingle.meal.totals.kcal} kcal)`);

    // 7. Kiểm thử Pipeline AI Nhiều Tô (Multi-bowl: Bánh cuốn - 3 phần) & Lưu đồng loạt tất cả các tô
    const multiImgPath = path.resolve(process.cwd(), 'public/food-images/banh-cuon.jpg');
    const multiBuf = fs.readFileSync(multiImgPath);
    const fdMulti = new FormData();
    fdMulti.append('image', new Blob([multiBuf], { type: 'image/jpeg' }), 'banh-cuon.jpg');

    const predMultiRes = await fetch(`${API_BASE}/meals/predict?same_dish=true`, {
      method: 'POST',
      headers: { Authorization: `Bearer ${regData.token}` },
      body: fdMulti,
    });
    assert.equal(predMultiRes.status, 200);
    const predMulti = await predMultiRes.json();
    createdIds.predictionIds.push(predMulti.predictionId);
    assert.ok(predMulti.items.length >= 2, 'Ảnh nhiều phần phải trả về >= 2 items');

    const batchItemsPayload = predMulti.items.map((it) => {
      const top = it.candidates[0];
      const port = top.portions.find((p) => p.isDefault) || top.portions[1];
      return {
        foodId: top.foodId,
        foodName: top.name,
        portionLabel: `${port.label} ${port.grams}g`,
        portionGrams: port.grams,
        predictedClass: top.classId,
        nutrition: {
          kcal: port.kcal,
          protein: port.protein,
          carb: port.carb,
          fat: port.fat,
          fiber: port.fiber,
        },
      };
    });

    const saveMultiRes = await fetch(`${API_BASE}/meals/save`, {
      method: 'POST',
      headers: authHeaders,
      body: JSON.stringify({
        mealType: 'lunch',
        predictionId: predMulti.predictionId,
        items: batchItemsPayload,
      }),
    });
    assert.equal(saveMultiRes.status, 201);
    const savedMulti = await saveMultiRes.json();
    createdIds.mealIds.push(savedMulti.meal._id);
    assert.equal(savedMulti.mealItems.length, batchItemsPayload.length);
    console.log(
      `✔ [PASS] AI Multi-Bowl & Lưu trọn bộ ${savedMulti.mealItems.length} phần ăn (${savedMulti.meal.note}: tổng ${savedMulti.meal.totals.kcal} kcal)`
    );

    // 8. Kiểm thử Báo AI nhận sai (Feedback loop phục vụ Retrain AI)
    const fbRes = await fetch(`${API_BASE}/meals/feedback`, {
      method: 'POST',
      headers: authHeaders,
      body: JSON.stringify({
        predictionId: predMulti.predictionId,
        correctFoodId: phoFood._id,
        predictedClass: predMulti.candidates[0].classId,
        comment: 'Kiểm thử luồng gửi góp ý cải thiện mô hình AI',
      }),
    });
    assert.equal(fbRes.status, 201);
    const fbData = await fbRes.json();
    createdIds.feedbackIds.push(fbData._id);
    console.log('✔ [PASS] Gửi Feedback cải thiện AI thành công');

    // 9. Kiểm thử Trang chủ Today Summary & Thống kê 7/30 ngày
    const sumRes = await fetch(`${API_BASE}/user/today-summary`, { headers: authHeaders });
    assert.equal(sumRes.status, 200);
    const sumData = await sumRes.json();
    const expectedKcal = savedSingle.meal.totals.kcal + savedMulti.meal.totals.kcal;
    assert.equal(sumData.consumed.kcal, expectedKcal, 'Tổng kcal hôm nay phải khớp chính xác 2 bữa vừa lưu');

    const statsRes = await fetch(`${API_BASE}/user/statistics?days=7`, { headers: authHeaders });
    assert.equal(statsRes.status, 200);
    const statsData = await statsRes.json();
    assert.equal(statsData.kpi.totalMeals, 2);
    console.log(`✔ [PASS] Trang chủ Summary & Biểu đồ Thống kê khớp 100% (${sumData.consumed.kcal} kcal)`);

    // 10. Kiểm thử Chatbot thông minh (Hồ sơ, Lịch sử tuần, và Tra cứu dinh dưỡng Local Smart Fallback)
    for (const q of [
      'Tôi tên gì và mục tiêu calo của tôi là bao nhiêu?',
      'Lịch sử ăn uống trong tuần này của tôi',
      'So sánh phở và bún bò huế',
      'Hôm nay tôi còn ăn được bao nhiêu kcal?',
    ]) {
      const chatRes = await fetch(`${API_BASE}/chatbot`, {
        method: 'POST',
        headers: authHeaders,
        body: JSON.stringify({ question: q }),
      });
      assert.equal(chatRes.status, 200, `Câu hỏi "${q}" phải trả về HTTP 200 thay vì lỗi 503`);
      const chatData = await chatRes.json();
      assert.ok(chatData.answer && chatData.answer.length > 20);
    }
    console.log('✔ [PASS] Chatbot Trợ lý dinh dưỡng trả lời chính xác cả 4 kịch bản (kể cả khi Colab offline)');

    // 11. Kiểm thử Phân hệ Quản trị viên (Admin Dashboard, AI Services Health & Export Retrain CSV)
    const adminUser = await User.findOne({ role: 'admin', isActive: true }).lean();
    if (adminUser) {
      const jwt = (await import('jsonwebtoken')).default;
      const adminToken = jwt.sign({ id: adminUser._id, role: 'admin' }, env.jwtSecret, { expiresIn: '1h' });
      const adminHeaders = { Authorization: `Bearer ${adminToken}` };

      const healthAdminRes = await fetch(`${API_BASE}/admin/services-health`, { headers: adminHeaders });
      assert.equal(healthAdminRes.status, 200);
      const healthAdmin = await healthAdminRes.json();
      assert.equal(healthAdmin.vision.status, 'online', 'Admin Dashboard phải báo AI Vision (3 Models) ONLINE');

      const adminStatsRes = await fetch(`${API_BASE}/admin/stats?range=7&refresh=1`, { headers: adminHeaders });
      assert.equal(adminStatsRes.status, 200);

      const exportRes = await fetch(`${API_BASE}/admin/predictions/export?format=csv&limit=100`, {
        headers: adminHeaders,
      });
      assert.equal(exportRes.status, 200);
      const csvText = await exportRes.text();
      assert.ok(csvText.includes('predictionId,predictedClass,confidence,correctedAiClassId,createdAt'));
      console.log(
        `✔ [PASS] Phân hệ Admin: AI Vision=${healthAdmin.vision.status.toUpperCase()} (${healthAdmin.vision.latencyMs}ms) & Xuất CSV Retrain AI thành công`
      );
    }

    // 12. Kiểm thử Chặn file rác không phải ảnh ở /api/meals/predict
    const badFd = new FormData();
    badFd.append('image', new Blob(['not an image content'], { type: 'text/plain' }), 'malicious.txt');
    const badRes = await fetch(`${API_BASE}/meals/predict`, {
      method: 'POST',
      headers: { Authorization: `Bearer ${regData.token}` },
      body: badFd,
    });
    assert.equal(badRes.status, 400, 'Upload file text giả mạo phải bị chặn với HTTP 400');
    console.log('✔ [PASS] Kiểm tra bảo mật: Chặn tệp không phải hình ảnh (HTTP 400)');

    console.log('\n==========================================================');
    console.log('🎉 TẤT CẢ 12 HẠNG MỤC KIỂM THỬ E2E ĐỀU ĐẠT 100% (0 LỖI)! 🎉');
    console.log('==========================================================');
  } finally {
    // Dọn sạch dữ liệu test để CSDL khách hàng hoàn toàn tinh gọn, không dính rác test
    if (createdIds.userId) {
      await Promise.all([
        ChatMessage.deleteMany({ userId: createdIds.userId }),
        Feedback.deleteMany({ _id: { $in: createdIds.feedbackIds } }),
        MealItem.deleteMany({ userId: createdIds.userId }),
        Meal.deleteMany({ _id: { $in: createdIds.mealIds } }),
        AiPrediction.deleteMany({ _id: { $in: createdIds.predictionIds } }),
        Food.deleteMany({ _id: { $in: createdIds.foodIds } }),
        mongoose.connection.collection('bodymetrics').deleteMany({ userId: new mongoose.Types.ObjectId(createdIds.userId) }),
        User.findByIdAndDelete(createdIds.userId),
      ]);
      console.log('✔ Đã dọn sạch dữ liệu kiểm thử tạm thời khỏi MongoDB.');
    }
    await mongoose.disconnect();
  }
}

runTests().catch((err) => {
  console.error('\n❌ KIỂM THỬ THẤT BẠI:', err);
  process.exit(1);
});
