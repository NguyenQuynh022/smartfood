import { askChatbot, ChatbotUnavailableError } from '../services/chatbot.service.js';
import {
  buildChatInput,
  displayName,
  getWeeklyMeals,
} from '../services/chatbotContext.service.js';
import ChatMessage from '../models/ChatMessage.js';
import Food from '../models/Food.js';

function removeAccents(str) {
  return String(str || '')
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .replace(/đ/g, 'd')
    .replace(/Đ/g, 'D')
    .toLowerCase()
    .trim();
}

// Trợ lý dự phòng nội bộ dựa trên CSDL dinh dưỡng & hồ sơ thật của người dùng khi server Colab/ngrok tạm ngắt
async function buildLocalSmartFallback(question, user, meals) {
  const normQ = removeAccents(question);
  const allFoods = await Food.find({ isActive: { $ne: false } })
    .select('name classId nutritionPer100g servingSizes mealTime ingredients')
    .lean();

  const matchedFoods = allFoods.filter((f) => {
    const fn = removeAccents(f.name);
    return fn && normQ.includes(fn);
  });

  const targetKcal = user?.targets?.kcal || 1500;
  const eatenKcal = (meals || []).reduce((acc, m) => acc + (Number(m.kcal) || 0), 0);
  const remainKcal = Math.max(targetKcal - eatenKcal, 0);

  // 1) So sánh hoặc tra cứu thông tin dinh dưỡng món ăn cụ thể có trong câu hỏi
  if (matchedFoods.length >= 2) {
    const lines = matchedFoods.slice(0, 3).map((f) => {
      const std = f.servingSizes?.find((s) => s.isDefault)?.grams || 400;
      const factor = std / 100;
      const kcal = Math.round((f.nutritionPer100g?.kcal || 0) * factor);
      const pro = Number(((f.nutritionPer100g?.protein || 0) * factor).toFixed(1));
      const carb = Number(((f.nutritionPer100g?.carb || 0) * factor).toFixed(1));
      const fat = Number(((f.nutritionPer100g?.fat || 0) * factor).toFixed(1));
      return `• ${f.name} (1 phần chuẩn ${std}g): ~${kcal} kcal | Đạm: ${pro}g | Carb: ${carb}g | Béo: ${fat}g`;
    });
    const lowest = [...matchedFoods].sort((a, b) => {
      const sa = a.servingSizes?.find((s) => s.isDefault)?.grams || 400;
      const sb = b.servingSizes?.find((s) => s.isDefault)?.grams || 400;
      return (a.nutritionPer100g?.kcal || 0) * sa - (b.nutritionPer100g?.kcal || 0) * sb;
    })[0];

    return (
      `Dựa trên Bảng thành phần dinh dưỡng chuẩn của SmartFood:\n` +
      `${lines.join('\n')}\n\n` +
      `💡 Nhận xét: Nếu bạn muốn kiểm soát năng lượng (hôm nay còn ${remainKcal.toLocaleString('vi-VN')} kcal), "${lowest.name}" là lựa chọn nhẹ calo hơn.`
    );
  }

  if (matchedFoods.length === 1) {
    const f = matchedFoods[0];
    const std = f.servingSizes?.find((s) => s.isDefault)?.grams || 400;
    const factor = std / 100;
    const kcal = Math.round((f.nutritionPer100g?.kcal || 0) * factor);
    const pro = Number(((f.nutritionPer100g?.protein || 0) * factor).toFixed(1));
    const carb = Number(((f.nutritionPer100g?.carb || 0) * factor).toFixed(1));
    const fat = Number(((f.nutritionPer100g?.fat || 0) * factor).toFixed(1));

    return (
      `Thông tin dinh dưỡng của món ${f.name} (khẩu phần chuẩn ${std}g):\n` +
      `• Năng lượng: ~${kcal} kcal (${Math.round(f.nutritionPer100g?.kcal || 0)} kcal/100g)\n` +
      `• Chất đạm (Protein): ${pro}g\n` +
      `• Tinh bột (Carb): ${carb}g\n` +
      `• Chất béo (Fat): ${fat}g\n` +
      (f.mealTime ? `• Thời điểm phù hợp: ${f.mealTime}\n` : '') +
      `\n📊 Hôm nay bạn đã nạp ${eatenKcal.toLocaleString('vi-VN')}/${targetKcal.toLocaleString('vi-VN')} kcal (còn lại ${remainKcal.toLocaleString('vi-VN')} kcal).`
    );
  }

  // 2) Hỏi hôm nay còn ăn được bao nhiêu calo / gợi ý món ăn
  if (
    normQ.includes('con an duoc') ||
    normQ.includes('con bao nhieu') ||
    normQ.includes('hom nay') ||
    normQ.includes('goi y') ||
    normQ.includes('thuc don') ||
    normQ.includes('giam can')
  ) {
    const suggestions = allFoods
      .map((f) => {
        const std = f.servingSizes?.find((s) => s.isDefault)?.grams || 300;
        return {
          name: f.name,
          grams: std,
          kcal: Math.round(((f.nutritionPer100g?.kcal || 100) * std) / 100),
          protein: Number((((f.nutritionPer100g?.protein || 0) * std) / 100).toFixed(1)),
        };
      })
      .filter((x) => x.kcal > 0 && x.kcal <= Math.max(remainKcal, 380))
      .sort((a, b) => b.protein - a.protein)
      .slice(0, 3);

    const sugText =
      suggestions.length > 0
        ? suggestions.map((s) => `• ${s.name} (${s.grams}g): ~${s.kcal} kcal, ${s.protein}g đạm`).join('\n')
        : '• Canh chua (350g): ~150 kcal, 14g đạm\n• Gỏi cuốn (160g): ~180 kcal, 10g đạm';

    return (
      `📊 Tình hình dinh dưỡng hôm nay của bạn:\n` +
      `• Mục tiêu: ${targetKcal.toLocaleString('vi-VN')} kcal/ngày\n` +
      `• Đã nạp: ${eatenKcal.toLocaleString('vi-VN')} kcal (${meals.length} bữa)\n` +
      `• Còn lại: ${remainKcal.toLocaleString('vi-VN')} kcal\n\n` +
      `🥗 Gợi ý món ăn phù hợp từ thư viện SmartFood:\n${sugText}`
    );
  }

  return (
    `Trợ lý LLM nâng cao (Colab) hiện đang tạm nghỉ, nhưng mình vẫn tra cứu được dữ liệu trực tiếp từ SmartFood cho bạn:\n` +
    `• Hôm nay bạn đã nạp ${eatenKcal.toLocaleString('vi-VN')}/${targetKcal.toLocaleString('vi-VN')} kcal (còn ${remainKcal.toLocaleString('vi-VN')} kcal).\n` +
    `• Bạn có thể hỏi tên bất kỳ món ăn Việt Nam nào (VD: "Phở bao nhiêu kcal?", "So sánh bún bò và hủ tiếu", "Hôm nay tôi còn ăn được bao nhiêu?") để mình tra cứu ngay nhé!`
  );
}

// Bữa vừa chụp nhưng chưa lưu: do app gửi lên, kiểm tra kỹ trước khi chuyển tiếp.
function sanitizeLastMeal(raw) {
  if (!Array.isArray(raw) || raw.length === 0) return null;
  const num = (v, max) => Math.min(Math.max(Number(v) || 0, 0), max);
  return raw.slice(0, 10).map((it) => ({
    ten: String(displayName(it)).slice(0, 80),
    gram: num(it.gram, 3000),
    kcal: num(it.kcal, 5000),
    protein_g: num(it.protein_g, 500),
  }));
}

// Trả lời câu hỏi về danh tính, tên, thể trạng cá nhân
function handleProfileQuestion(user) {
  if (!user) {
    return 'Mình chưa tìm thấy hồ sơ của bạn. Bạn hãy vào tab Hồ sơ để cập nhật thông tin nhé!';
  }

  const name = user.fullName || 'Bạn';
  const gender = user.gender === 'female' ? 'Nữ' : user.gender === 'male' ? 'Nam' : 'Chưa cập nhật';
  const currentYear = new Date().getFullYear();
  const age = user.birthYear ? currentYear - Number(user.birthYear) : null;
  const ageStr = age ? `${age} tuổi (sinh năm ${user.birthYear})` : 'Chưa cập nhật';

  const heightStr = user.heightCm ? `${user.heightCm} cm` : 'Chưa cập nhật';
  const weightStr = user.weightKg ? `${user.weightKg} kg` : 'Chưa cập nhật';

  let bmiStr = '';
  if (user.heightCm && user.weightKg) {
    const h = user.heightCm / 100;
    const bmiVal = (user.weightKg / (h * h)).toFixed(1);
    let bmiNote = 'Thể trạng cân đối';
    if (bmiVal < 18.5) bmiNote = 'Thể trạng hơi gầy';
    else if (bmiVal >= 25) bmiNote = 'Thể trạng thừa cân';
    bmiStr = ` (BMI: ${bmiVal} - ${bmiNote})`;
  }

  const actMap = {
    sedentary: 'Ít vận động (ngồi nhiều)',
    light: 'Vận động nhẹ (đi lại nhẹ, 1-3 ngày/tuần)',
    moderate: 'Vận động vừa (tập thể dục 3-5 ngày/tuần)',
    active: 'Vận động nhiều (tập thể thao 6-7 ngày/tuần)',
    very_active: 'Vận động rất nhiều (cường độ cao)',
  };
  const actStr = actMap[user.activityLevel] || 'Vận động nhẹ';

  const goalMap = {
    lose: 'Giảm cân',
    maintain: 'Duy trì cân nặng',
    gain_muscle: 'Tăng cơ bắp',
    balanced: 'Cân bằng dinh dưỡng',
  };
  const goalStr = goalMap[user.goal] || 'Giảm cân';

  const targetKcal = user.targets?.kcal || 1200;
  const bmr = user.targets?.bmr ? `${user.targets.bmr} kcal` : null;
  const tdee = user.targets?.tdee ? `${user.targets.tdee} kcal` : null;

  return (
    `Chào bạn ${name}! Dưới đây là thông tin hồ sơ của bạn trên SmartFood:\n` +
    `• Họ và tên: ${name}\n` +
    `• Giới tính: ${gender}\n` +
    `• Độ tuổi: ${ageStr}\n` +
    `• Chiều cao: ${heightStr} | Cân nặng: ${weightStr}${bmiStr}\n` +
    `• Mức độ vận động: ${actStr}\n` +
    `• Mục tiêu hiện tại: ${goalStr}\n` +
    `• Mục tiêu năng lượng: ${targetKcal.toLocaleString('vi-VN')} kcal/ngày` +
    (bmr && tdee ? ` (BMR: ${bmr}, TDEE: ${tdee})\n` : '\n') +
    `\nHồ sơ của bạn đã được kết nối với trợ lý. Bạn có thể hỏi mình bất kỳ câu hỏi nào về gợi ý thực đơn hôm nay nhé!`
  );
}

// Trả lời câu hỏi về lịch sử bữa ăn trong tuần / những ngày qua
function handleWeeklyMealsQuestion(weekly) {
  if (!weekly || !weekly.days || weekly.days.length === 0) {
    return (
      'Trong vòng 1 tuần qua, hệ thống chưa ghi nhận bữa ăn nào từ bạn.\n' +
      'Bạn hãy dùng tính năng chụp món ăn trên ứng dụng để lưu lại nhật ký dinh dưỡng mỗi ngày nhé!'
    );
  }

  let text = `Dưới đây là thống kê các bữa ăn của bạn trong 7 ngày qua:\n\n`;

  for (const day of weekly.days) {
    text += `📅 ${day.dateLabel} (${day.meals.length} bữa - Tổng: ${day.totalKcal.toLocaleString('vi-VN')} kcal):\n`;
    for (const m of day.meals) {
      text += `   • ${m.bua} (${m.time}): ${m.mon} - ${m.kcal} kcal\n`;
    }
    text += `\n`;
  }

  const avgKcal = Math.round(weekly.totalKcal / weekly.days.length);
  text +=
    `📊 Tổng cộng: ${weekly.totalMeals} bữa ăn ghi nhận trong ${weekly.days.length} ngày, ` +
    `tổng năng lượng: ${weekly.totalKcal.toLocaleString('vi-VN')} kcal (trung bình ~${avgKcal.toLocaleString('vi-VN')} kcal/ngày).\n` +
    `Hãy tiếp tục duy trì chụp món đều đặn để theo dõi dinh dưỡng chính xác nhất!`;

  return text;
}

export async function chat(req, res) {
  const question = typeof req.body.question === 'string' ? req.body.question.trim() : '';
  if (!question || question.length > 500) {
    return res.status(400).json({ message: 'Câu hỏi phải từ 1 đến 500 ký tự' });
  }

  try {
    const userId = req.user?.id || req.user?._id;
    const { user, profile, meals } = await buildChatInput(userId);

    const normQ = removeAccents(question);

    // 1) Kiểm tra xem người dùng có hỏi về tên, danh tính, thông tin hồ sơ không
    const isProfileQuery =
      normQ.includes('toi ten gi') ||
      normQ.includes('ten toi la gi') ||
      normQ.includes('ten cua toi') ||
      normQ.includes('toi la ai') ||
      normQ.includes('ho so cua toi') ||
      normQ.includes('thong tin cua toi') ||
      normQ.includes('toi bao nhieu tuoi') ||
      normQ.includes('chieu cao cua toi') ||
      normQ.includes('can nang cua toi') ||
      normQ.includes('the trang cua toi') ||
      normQ.includes('chi so cua toi') ||
      normQ.includes('muc tieu cua toi') ||
      normQ.includes('muc tieu calo');

    if (isProfileQuery && user) {
      const answer = handleProfileQuestion(user);
      if (userId) {
        await Promise.allSettled([
          ChatMessage.create({ userId, role: 'user', content: question }),
          ChatMessage.create({ userId, role: 'assistant', content: answer }),
        ]);
      }
      return res.json({
        answer,
        warnings: [],
        profileUsed: true,
        mealsCount: meals.length,
      });
    }

    // 2) Kiểm tra xem người dùng có hỏi về số bữa ăn trong tuần / lịch sử ăn uống
    const isWeeklyQuery =
      normQ.includes('1 tuan') ||
      normQ.includes('mot tuan') ||
      normQ.includes('tuan nay') ||
      normQ.includes('tuan qua') ||
      normQ.includes('may bua') ||
      normQ.includes('so bua an') ||
      normQ.includes('lich su an') ||
      normQ.includes('an gi trong tuan') ||
      normQ.includes('da an nhung gi') ||
      normQ.includes('hom qua toi an gi') ||
      normQ.includes('cac bua an');

    if (isWeeklyQuery && userId) {
      const weekly = await getWeeklyMeals(userId);
      const answer = handleWeeklyMealsQuestion(weekly);
      await Promise.allSettled([
        ChatMessage.create({ userId, role: 'user', content: question }),
        ChatMessage.create({ userId, role: 'assistant', content: answer }),
      ]);
      return res.json({
        answer,
        warnings: [],
        profileUsed: true,
        mealsCount: weekly.totalMeals,
      });
    }

    // 3) Lấy 4 tin nhắn gần nhất làm history nếu client không gửi (rút gọn ký tự để tránh tràn context)
    let history = req.body.history;
    if (!history && userId) {
      const recentMessages = await ChatMessage.find({ userId })
        .sort({ createdAt: -1 })
        .limit(4)
        .lean();
      if (recentMessages.length > 0) {
        history = recentMessages.reverse().map((m) => ({
          role: m.role,
          content: String(m.content || '').slice(0, 200),
        }));
      }
    }

    const data = await askChatbot({
      question,
      profile,
      meals,
      lastMeal: sanitizeLastMeal(req.body.lastMeal),
      history,
    });

    // Lưu vào lịch sử ChatMessage trong MongoDB
    if (userId) {
      await Promise.allSettled([
        ChatMessage.create({ userId, role: 'user', content: question }),
        ChatMessage.create({ userId, role: 'assistant', content: data.answer }),
      ]);
    }

    return res.json({
      answer: data.answer,
      warnings: data.canh_bao || [],
      profileUsed: Boolean(profile),
      mealsCount: meals.length,
    });
  } catch (err) {
    console.error('[chatbot]', err.message);
    if (err instanceof ChatbotUnavailableError) {
      try {
        const userId = req.user?.id || req.user?._id;
        const { user, meals } = await buildChatInput(userId);
        const smartAnswer = await buildLocalSmartFallback(question, user, meals);
        if (userId) {
          await Promise.allSettled([
            ChatMessage.create({ userId, role: 'user', content: question }),
            ChatMessage.create({ userId, role: 'assistant', content: smartAnswer }),
          ]);
        }
        return res.json({
          answer: smartAnswer,
          warnings: [],
          profileUsed: Boolean(user),
          mealsCount: meals.length,
          fallbackMode: 'local_nutrition_db',
        });
      } catch (fbErr) {
        console.error('[chatbot-fallback]', fbErr.message);
      }
      return res.status(503).json({
        answer: 'Chatbot hiện chưa sẵn sàng. Vui lòng thử lại sau ít phút nhé.',
        error: 'chatbot_unavailable',
        detail: err.message,
      });
    }
    return res.status(500).json({ message: 'Lỗi máy chủ nội bộ', detail: err.message });
  }
}

export async function getHistory(req, res) {
  try {
    const userId = req.user?.id || req.user?._id;
    const messages = await ChatMessage.find({ userId })
      .sort({ createdAt: 1 })
      .limit(50)
      .lean();
    return res.json({ messages });
  } catch (err) {
    return res.status(500).json({ message: 'Không thể lấy lịch sử chat' });
  }
}
