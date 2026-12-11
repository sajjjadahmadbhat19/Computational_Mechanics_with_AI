
load DATA.mat

load AA.mat

p1 = plot(TENSION_SS_EXP(:,1), TENSION_SS_EXP(:,2), ...
    'Color', 'b', ...   % MATLAB blue
    'LineWidth', 2.5, ...
    'LineStyle', '-', ...
    'Marker', 'none', ...
    'MarkerSize', 6, ...
    'MarkerFaceColor', 'blue', ...
    'DisplayName', 'A-K Explicit');

hold on;


p2 = plot(TENSION_SS_IMP(:,1), TENSION_SS_IMP(:,2), ...
    'Color', 'r', ...  % green
    'LineWidth', 2.5, ...
    'Marker', 'none', ...
    'MarkerSize', 6, ...
    'LineStyle', '--', ...
    'DisplayName', 'A-K Implicit');


p3 = plot(TENSION_SS_DD(:,1), TENSION_SS_DD(:,2), ...
    'Color', [27 94 32]/255, ...  % green
    'LineWidth', 2.5, ...
    'Marker', 'none', ...
    'MarkerSize', 6, ...
    'LineStyle', '-.', ...
    'DisplayName', '\rho CP');



p4 = plot(AA(:,1), AA(:,2), ...
    'Color', 'c', ...  % green
    'LineWidth', 2.5, ...
    'Marker', 'none', ...
    'MarkerSize', 6, ...
    'LineStyle', '--', ...
    'DisplayName', 'FEniCS - Patra');


%p3 = plot(FEMCOMP(:,1), FEMCOMP(:,2), ...
%    'Color', [0.49 0.18 0.56], ...  % purple
%    'LineWidth', 2.5, ...
%    'Marker', 'o', ...
%    'MarkerSize', 6, ...
%    'LineStyle', '-');

axis([0 1.0 0 300])   % [xmin xmax ymin ymax]




ax = gca;

% Tick label font size
ax.FontSize = 14;          % try 14–18 for papers
ax.FontWeight = 'bold';

% Tick length (fraction of axis length)
ax.TickLength = [0.015 0.015];

% Axis line thickness
ax.LineWidth = 1.5;

ax.XTick = 0:0.2:1.0;
ax.YTick = 0:50:300;

ax.XTickLabel = arrayfun(@(x) sprintf('%.2f', x), ax.XTick, 'UniformOutput', false);
ax.YTickLabel = arrayfun(@(y) sprintf('%d', y), ax.YTick, 'UniformOutput', false);


%% Axes labels
xlabel('Logstrain', 'FontSize', 18, 'FontWeight', 'bold');
ylabel('Stress - y (MPa)', 'FontSize', 18, 'FontWeight', 'bold');
set(gca, 'FontSize', 16)

%% Title
title('', ...
    'FontSize', 16, 'FontWeight', 'bold');

box off;
grid off;
legend boxoff;


% Putting labels in Latex
ax = gca;
ax.FontSize = 20;
ylabel(ax, 'Stress $\sigma_{yy}$', 'Interpreter', 'latex');
xlabel(ax, 'Log strain $\varepsilon_{yy}$', 'Interpreter', 'latex');

% Putting labels in Latex FOR SHEAR
ax = gca;

xlabel(ax, 'Logstrain $\epsilon_{yy}$', ...
       'Interpreter', 'latex', 'FontSize', 24);   % $\eta$

ylabel(ax, 'Stress $\sigma_{yy}$', ...
       'Interpreter', 'latex', 'FontSize', 24);


%EXPORT

f = gcf;

exportgraphics(f,"TENSION_EXP_IMP_DD.pdf",ContentType="vector")

