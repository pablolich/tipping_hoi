function lever_2023_webs(codeDir, outDir, n, webs)
% Food webs drawn with the code of Lever et al. 2023, written to outDir/web_<n>_<k>.json for every k in webs.
% inputs/make/lever_2023_webs.jl then selects the webs used here.
%
%   lever_2023_webs(codeDir, outDir, 4, 1:64)
%   lever_2023_webs(codeDir, outDir, 10, [1:200 1001:1200 2001:2200 3001:3200])
%
% codeDir is the folder of that code with the package +code.  Its default parameters are used, except for the number of
% species and, at 4 species, the tolerance on the connectance (0.03; no number of links is within the default 0.02).
addpath(codeDir);
P = load(fullfile(codeDir, 'parametersets', 'PARAMSET_default_v1.mat'));
name = sprintf('webs_n%d', n);
P.S = n; P.NRspec = n; P.dCONN = 0.02 + 0.01 * (n == 4); P.SETNAME = name;
P.resultsKey_TOPOLOGY = name; P.resultsKey_Neq_M = name; P.resultsKey_INTDIST = name;
P.paramSetFolder = fullfile(outDir, 'parametersets');
results = fullfile(outDir, 'results');
if ~exist(P.paramSetFolder, 'dir'), mkdir(P.paramSetFolder); end
if ~exist(results, 'dir'), mkdir(results); end
save(fullfile(P.paramSetFolder, ['PARAMSET_' name '.mat']), '-struct', 'P');
for k = webs
    rng(100000 * n + k, 'twister');
    try
        d = load(code.assign_parameters.makeNETWORK(k, results, name, P.paramSetFolder, true));
    catch                                                 % no web found in 1000 attempts
        continue
    end
    o = struct('web', k);
    for field = {'Neq_target', 'INT_list_t_REL', 'kappa', 'Ri', 'Ki', 'Jk', 'totFeedRate', 'RT'}
        o.(field{1}) = d.(field{1});
    end
    f = fopen(fullfile(outDir, sprintf('web_%d_%04d.json', n, k)), 'w');
    fprintf(f, '%s', jsonencode(o));
    fclose(f);
end
end
