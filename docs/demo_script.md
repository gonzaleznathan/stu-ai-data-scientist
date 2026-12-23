# 90-second demo script

Works for a video or a live interview. Start with `streamlit run app.py --server.address localhost`. Ask one practice question first, so the model
is already loaded.

| Time | Show | Say |
|---|---|---|
| 0–10 s | The top of **Ask Stu** | "AI can sound confident and be wrong. This is Stu, an AI data scientist that checks its own work." |
| 10–30 s | Penguins, "Do the three species differ in body mass?", press **Ask Stu** | "I ask in plain English. The model can only pick from six approved tools. It can't write code, and nothing runs until I approve." |
| 30–45 s | Press **Approve and run** | "Python does the math. The model explains it, and Python checks every number it wrote." |
| 45–65 s | **Real AI answers**, first example | "Here's a real mistake. The AI said tutored students studied more. Both numbers are real, but it swapped the groups. Stu caught it." |
| 65–80 s | **Evaluation** | "I tested three models on 40 questions. The best got all 28 analyses right and refused all 12 it should. The smallest got 10 of 28." |
| 80–90 s | Stay there | "The first version of the checker missed that swap. A read-through of every answer exposed it, so it was fixed, and both scores are reported." |

## Tips

- In a video, cut out the wait. On this Mac, planning takes about 6 seconds and explaining about 9.
- `qwen3.5:9b` scored best. Close other large apps first, because it needs most of the memory. `qwen2.5:7b` is the lighter backup.
- If a model fails live, choose **Demo mode** and say so. The math and checks still work.
- A good live moment: ask "Would drinking more coffee raise a student's exam score?" and let Stu refuse.
