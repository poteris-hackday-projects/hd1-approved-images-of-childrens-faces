# Photo safety classifier: methodology (hack day)

## Purpose
Generative AI can rebuild or alter a person's face from a photo. We want a quick, consistent way to decide whether a photo of a child is safe to share, by checking how much of their face can be seen.

## Evidence reviewed

### 1. Cho et al. (2026), *How much of a face is a face: exploring reidentification potential with generative AI*
- **Method:** The researchers took synthetic high-quality face images and analysed 8,702 of them after quality checks. They covered combinations of eyebrows, eyes, nose and mouth with noise, rebuilt the hidden parts with an SDXL inpainting model, and then used an open-source face-recognition model to check whether each rebuilt face matched the original.
- **One feature hidden:** The rebuilt face still matched 98–99.9% of the time, so hiding one feature, even the eyes, gave very little protection.
- **Three features hidden:** Match rates fell to roughly 47–71%.

### 2. Yin et al. (Michigan State / NEC Labs / UCSD): turning a side profile into a front-facing face
- AI can produce a front-facing face from a side profile.
- The result is fairly accurate, but gets worse as the head turns further away from the camera.

### 3. Hu et al. (Tsinghua / Baidu / Bristol), *Identity-Consistent Video Generation under Large Facial-Angle Variations*
- Keeping someone recognisable is harder when the AI only has one photo of them.

## What we concluded
- A side profile makes it harder to recreate a child convincingly, and quality drops noticeably for fully side-on shots. It doesn't prevent it, though.
- A profile still shows hair, ears, jawline and nose shape. That can be enough for an altered image to look like the child to people who know them.
- The most protective options are hiding core features or having the face turned well away from the camera.

## Decision rule

| What's visible | Safe to share? |
|---|---|
| Both eyes | No |
| Nose | No |
| One eye, nose not visible | Yes |
| No eyes, nose not visible | Yes *(implied, to confirm)* |

- If either "No" condition applies, the photo is not safe.
- If there are several children in a photo, every face has to pass.
- If the model isn't sure, the answer is No.

## Why these two features
- **Both eyes visible** means the face is mostly towards the camera. That's the situation the paper found almost impossible to protect.
- **Nose visible:** the paper found the nose was the easiest single feature for AI to fill back in, so a visible nose plus the face around it gives a lot to work with.
- **One eye with no nose** generally means the face is turned well away or partly covered. That's the closest practical match to the "most features hidden" conditions that gave the most protection.

## Model approach
1. Detect every face in the photo.
2. For each face, work out whether each eye and the nose can be seen, using facial landmarks or a visibility classifier.
3. Apply the decision rule to each face, then give the whole photo a single pass or fail result.
4. **Licensing:** we're leaving out models whose licences don't allow commercial use, so the tool can be used for fundraising materials.

## Evaluation
- Put together a labelled test set of photos that look like the ones we share, using stock images. People label them using the rule above.
- Tune the model's threshold to keep false "safe" results as low as possible.
- A person still signs off before anything is published.

## Limitations
- A child can be identified without their face: hair, ears, uniform, name badges, school logos and backgrounds can all do it. This rule doesn't check for any of those.
- Even when all features were hidden, the paper still got a match about a third of the time. "Safe" means lower risk, not no risk.

## References
- Cho C, Liu Y, Jiang B, McNeil AJ, Dawant BM, Landman BA, Tkaczyk ER. How much of a face is a face: exploring reidentification potential with generative AI. *J Med Imaging*. 2026;13(Suppl 1):S11202. https://pmc.ncbi.nlm.nih.gov/articles/PMC12906867/
- Yin X, Yu X, Sohn K, Liu X, Chandraker M. Face frontalization from profile images (MSU / NEC Labs / UCSD).
- Hu B, Qi Z, Huang G, Xu Z, Zhang R, Ye C, Zhou J, Li X, Wang J. Identity-Consistent Video Generation under Large Facial-Angle Variations (Tsinghua / Baidu / Bristol / CUHK-Shenzhen).
