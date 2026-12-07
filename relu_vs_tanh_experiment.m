clear; clc; close all;

img_dir = 'my_images';
cropsPerImg = 60;
crop_dim = 8;
layerWidth = 32;
total_epochs = 100;
momFactor = 0.9;
scale_inputs = false;
seedVal = 42;

relu_lr_list = [1e-4, 3e-4, 1e-3, 2e-3, 5e-3, 0.02, 0.05];
tanhLrList = [1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.2];

file_hits = [];
if exist(img_dir, 'dir')
    file_hits = [dir(fullfile(img_dir, '*.jpg')); ...
                 dir(fullfile(img_dir, '*.jpeg')); ...
                 dir(fullfile(img_dir, '*.png'))];
end

if numel(file_hits) >= 2
    classCount = numel(file_hits);
    img_cells = cell(classCount, 1);
    labelNames = cell(classCount, 1);
    for imgIdx = 1:classCount
        raw_pic = double(imread(fullfile(img_dir, file_hits(imgIdx).name)));
        if max(raw_pic(:)) > 255, raw_pic = raw_pic / 257.0; end
        if size(raw_pic, 3) == 1, raw_pic = repmat(raw_pic, [1, 1, 3]); end
        raw_pic = raw_pic(:, :, 1:3);
        minSide = min(size(raw_pic, 1), size(raw_pic, 2));
        row_off = floor((size(raw_pic, 1) - minSide) / 2) + 1;
        colOff = floor((size(raw_pic, 2) - minSide) / 2) + 1;
        sq_crop = raw_pic(row_off:row_off+minSide-1, colOff:colOff+minSide-1, :);
        gridIdx = round(linspace(1, minSide, 64));
        img_cells{imgIdx} = sq_crop(gridIdx, gridIdx, :);
        [~, labelNames{imgIdx}] = fileparts(file_hits(imgIdx).name);
    end
else
    rng(seedVal);
    [grid_x, gridY] = meshgrid(linspace(0, 1, 64), linspace(0, 1, 64));
    pattern_set = {sin(2*pi*10*gridY), sin(2*pi*10*grid_x), ...
                   sin(2*pi*8*(grid_x+gridY)), sin(2*pi*8*grid_x).*sin(2*pi*8*gridY)};
    labelNames = {'Horiz Stripes', 'Vert Stripes', 'Diagonal', 'Checker Dots'};
    classCount = 4;
    img_cells = cell(classCount, 1);
    for imgIdx = 1:classCount
        tmpImg = zeros(64, 64, 3);
        for ch_i = 1:3
            tmpImg(:, :, ch_i) = 128 + 65 * pattern_set{imgIdx} + 28 * randn(64, 64);
        end
        img_cells{imgIdx} = max(0, min(255, tmpImg));
    end
end
fprintf('Using %d images: %s\n', classCount, strjoin(labelNames, ', '));

rng(seedVal);
sample_cnt = classCount * cropsPerImg;
featMat = zeros(crop_dim * crop_dim * 3, sample_cnt);
y_vec = zeros(sample_cnt, 1);
colPtr = 1;
for imgIdx = 1:classCount
    cur_img = img_cells{imgIdx};
    for patchIdx = 1:cropsPerImg
        r_pos = randi(64 - crop_dim + 1);
        cPos = randi(64 - crop_dim + 1);
        sub_patch = cur_img(r_pos:r_pos+crop_dim-1, cPos:cPos+crop_dim-1, :);
        featMat(:, colPtr) = sub_patch(:);
        y_vec(colPtr) = imgIdx;
        colPtr = colPtr + 1;
    end
end
featMat = bsxfun(@minus, featMat, mean(featMat, 2));
if scale_inputs
    featMat = featMat / 128.0;
end

net_dims = [size(featMat, 1), layerWidth, layerWidth, layerWidth, layerWidth, classCount];
numLayers = numel(net_dims) - 1;
init_std1 = 0.01;
if scale_inputs, init_std1 = sqrt(1 / size(featMat, 1)); end

actModes = {'relu', 'tanh'};
lr_sets = {relu_lr_list, tanhLrList};
bestResults = cell(2, 1);

for mode_i = 1:2
    curAct = actModes{mode_i};
    cand_lrs = lr_sets{mode_i};
    topScore = [inf, inf];
    top_rec = [];

    for lrIdx = 1:numel(cand_lrs)
        step_lr = cand_lrs(lrIdx);
        rng(seedVal);
        wtCells = cell(numLayers, 1);
        bias_cells = cell(numLayers, 1);
        velW = cell(numLayers, 1);
        vel_b = cell(numLayers, 1);
        for lyr_i = 1:numLayers
            wScale = 0.22;
            if lyr_i == 1, wScale = init_std1; end
            wtCells{lyr_i} = wScale * randn(net_dims(lyr_i+1), net_dims(lyr_i));
            bias_cells{lyr_i} = zeros(net_dims(lyr_i+1), 1);
            velW{lyr_i} = zeros(size(wtCells{lyr_i}));
            vel_b{lyr_i} = zeros(size(bias_cells{lyr_i}));
        end

        err_trace = nan(total_epochs, 1);
        satTrace = nan(total_epochs, 1);
        blew_up = false;
        tStart = tic;

        for ep_i = 1:total_epochs
            actStack = cell(numLayers, 1);
            pre_stack = cell(numLayers - 1, 1);
            actStack{1} = featMat;
            for lyr_i = 1:numLayers-1
                pre_stack{lyr_i} = bsxfun(@plus, wtCells{lyr_i} * actStack{lyr_i}, bias_cells{lyr_i});
                if mode_i == 1
                    actStack{lyr_i+1} = max(0, pre_stack{lyr_i});
                else
                    actStack{lyr_i+1} = tanh(pre_stack{lyr_i});
                end
            end
            outScores = bsxfun(@plus, wtCells{numLayers} * actStack{numLayers}, bias_cells{numLayers});
            if any(~isfinite(outScores(:))) || max(abs(outScores(:))) > 1e4
                blew_up = true;
                break;
            end

            norm_scores = bsxfun(@minus, outScores, max(outScores, [], 1));
            probMat = bsxfun(@rdivide, exp(norm_scores), sum(exp(norm_scores), 1));
            [~, pred_cls] = max(outScores, [], 1);
            err_trace(ep_i) = mean(pred_cls(:) ~= y_vec(:));
            if mode_i == 1
                satTrace(ep_i) = mean(actStack{2}(:) <= 0);
            else
                satTrace(ep_i) = mean(abs(actStack{2}(:)) > 0.95);
            end

            gradZ = probMat;
            lin_ids = sub2ind(size(gradZ), y_vec(:)', 1:sample_cnt);
            gradZ(lin_ids) = gradZ(lin_ids) - 1.0;
            for lyr_i = numLayers:-1:1
                gradW = (gradZ * actStack{lyr_i}') / sample_cnt;
                grad_b = sum(gradZ, 2) / sample_cnt;
                if lyr_i > 1
                    gradAct = wtCells{lyr_i}' * gradZ;
                    if mode_i == 1
                        gradZ = gradAct .* double(pre_stack{lyr_i-1} > 0);
                    else
                        gradZ = gradAct .* (1.0 - actStack{lyr_i}.^2);
                    end
                end
                velW{lyr_i} = momFactor * velW{lyr_i} - step_lr * gradW;
                vel_b{lyr_i} = momFactor * vel_b{lyr_i} - step_lr * grad_b;
                wtCells{lyr_i} = wtCells{lyr_i} + velW{lyr_i};
                bias_cells{lyr_i} = bias_cells{lyr_i} + vel_b{lyr_i};
            end
        end

        if blew_up, continue; end
        hit_idx = find(err_trace <= 0.25, 1, 'first');
        crossEp = NaN;
        sort_ep = 9999;
        if ~isempty(hit_idx), crossEp = hit_idx; sort_ep = hit_idx; end
        runScore = [sort_ep, min(err_trace)];
        if runScore(1) < topScore(1) || (runScore(1) == topScore(1) && runScore(2) < topScore(2))
            topScore = runScore;
            top_rec = struct('step_lr', step_lr, 'crossEp', crossEp, ...
                             'err_trace', err_trace, 'satTrace', satTrace, ...
                             'elapsed_ms', 1000 * toc(tStart));
        end
    end
    assert(~isempty(top_rec), 'All learning rates diverged for %s. Try smaller values.', curAct);
    bestResults{mode_i} = top_rec;
end

relu_rec = bestResults{1};
tanhRec = bestResults{2};
reluEpTxt = 'never';
if ~isnan(relu_rec.crossEp), reluEpTxt = sprintf('%d', relu_rec.crossEp); end
tanh_ep_txt = 'never';
if ~isnan(tanhRec.crossEp), tanh_ep_txt = sprintf('%d', tanhRec.crossEp); end

fprintf('\n--- RESULTS (Target: <= 25%% Training Error) ---\n');
fprintf('ReLU (best lr=%.4g): 25%% at epoch %s | final err=%.1f%% | time=%.0f ms\n', ...
    relu_rec.step_lr, reluEpTxt, 100*relu_rec.err_trace(end), relu_rec.elapsed_ms);
fprintf('tanh (best lr=%.4g): 25%% at epoch %s | final err=%.1f%% | time=%.0f ms\n', ...
    tanhRec.step_lr, tanh_ep_txt, 100*tanhRec.err_trace(end), tanhRec.elapsed_ms);
fprintf('tanh Layer-1 saturated (|output|>0.95): %.1f%%\n', 100*tanhRec.satTrace(end));
if ~isnan(relu_rec.crossEp) && ~isnan(tanhRec.crossEp)
    fprintf('Speedup: ReLU reached 25%% error %.2fx faster than tanh!\n', tanhRec.crossEp / relu_rec.crossEp);
end

chart_fig = figure('Color', 'w', 'Position', [100, 100, 960, 420]);
subplot(1, 2, 1); hold on; grid on;
plot([1, total_epochs], [25, 25], ':k', 'LineWidth', 1.2, 'DisplayName', '25% target');
plot(1:total_epochs, 100*tanhRec.err_trace, '--r', 'LineWidth', 2.4, ...
    'DisplayName', sprintf('tanh (lr=%.4g, ep=%s)', tanhRec.step_lr, tanh_ep_txt));
plot(1:total_epochs, 100*relu_rec.err_trace, '-b', 'LineWidth', 2.6, ...
    'DisplayName', sprintf('ReLU (lr=%.4g, ep=%s)', relu_rec.step_lr, reluEpTxt));
xlabel('Epoch'); ylabel('Training Error (%)');
title('Training Error (Lower & Faster = Better)');
ylim([0, 100]); legend('Location', 'northeast');

subplot(1, 2, 2); hold on; grid on;
plot(1:total_epochs, 100*tanhRec.satTrace, '--r', 'LineWidth', 2.3, 'DisplayName', 'tanh saturated (|A1|>0.95)');
plot(1:total_epochs, 100*relu_rec.satTrace, '-b', 'LineWidth', 2.3, 'DisplayName', 'ReLU inactive (A1=0)');
xlabel('Epoch'); ylabel('Layer-1 Neurons (%)');
title('Why tanh Slows Down: Neuron Saturation');
ylim([0, 105]); legend('Location', 'southeast');
print(chart_fig, 'relu_vs_tanh_graph.png', '-dpng', '-r200');

thumbFig = figure('Color', 'w', 'Position', [120, 560, 220*classCount, 220]);
for imgIdx = 1:classCount
    subplot(1, classCount, imgIdx);
    image(uint8(img_cells{imgIdx})); axis image off;
    title(labelNames{imgIdx}, 'Interpreter', 'none');
end
print(thumbFig, 'images_used.png', '-dpng', '-r180');
fprintf('Saved: relu_vs_tanh_graph.png and images_used.png\n');