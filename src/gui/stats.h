void CuRast::makeStats(){
	auto editor = CuRast::instance;

	if(CuRastSettings::showStats){

		ImVec2 kernelWindowSize = {720, 660};
		ImGui::SetNextWindowPos({10, 100}, ImGuiCond_Once);
		ImGui::SetNextWindowSize(kernelWindowSize, ImGuiCond_Once);

		if(ImGui::Begin("Stats")){

			static ImGuiTableFlags flags = ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg;
			ImGui::Text("Stats: ");
			if (ImGui::BeginTable("Stats", 2, flags)){

				// HEADER
				ImGui::TableSetupColumn("Label");
				ImGui::TableSetupColumn("Value");
				ImGui::TableHeadersRow();

				{ // FPS
					ImGui::TableNextRow();
					ImGui::TableSetColumnIndex(0);
					ImGui::TextUnformatted("FPS");
					ImGui::TableSetColumnIndex(1);
					string str = format("{:.1f}", VKRenderer::fps);
					ImGui::TextUnformatted(str.c_str());
				}

				{ // RENDERED TRIANGLES
					ImGui::TableNextRow();
					ImGui::TableSetColumnIndex(0);
					ImGui::TextUnformatted("rendered triangles");

					ImGui::TableSetColumnIndex(1);
					string str = format(getSaneLocale(),"{:L}", Runtime::numRenderedTriangles);
					ImGui::TextUnformatted(str.c_str());
				}

				{ // Key
					ImGui::TableNextRow();
					ImGui::TableSetColumnIndex(0);
					ImGui::TextUnformatted("Recent Key Input");

					static string str = " ";
					if(Runtime::frame_keys.size() > 0){
						int key = Runtime::frame_keys[0];
						int scancode = Runtime::frame_actions[0];
						int action = Runtime::frame_mods[0];
						str = format("key: {}, code: {}, action: {}", key, scancode, action);
					}

					ImGui::TableSetColumnIndex(1);
					ImGui::TextUnformatted(str.c_str());
				}

				{ // Mouse
					ImGui::TableNextRow();
					ImGui::TableSetColumnIndex(0);
					ImGui::TextUnformatted("Mouse Position");

					string str = format("{:5} - {:5}", 
						Runtime::mouseEvents.pos_x,
						Runtime::mouseEvents.pos_y
					);

					ImGui::TableSetColumnIndex(1);
					ImGui::TextUnformatted(str.c_str());
				}

				{ // Hovered Mesh Index
					ImGui::TableNextRow();
					ImGui::TableSetColumnIndex(0);
					ImGui::TextUnformatted("Hovered Mesh Id");

					string str = format("{:5}", editor->deviceState->hovered_meshId);

					ImGui::TableSetColumnIndex(1);
					ImGui::TextUnformatted(str.c_str());
				}

				{ // Hovered Triangle Index
					ImGui::TableNextRow();
					ImGui::TableSetColumnIndex(0);
					ImGui::TextUnformatted("Hovered Triangle Index");

					string str = format("{:5}", editor->deviceState->hovered_triangleIndex);

					ImGui::TableSetColumnIndex(1);
					ImGui::TextUnformatted(str.c_str());
				}

				{ // GPU Memory
					int64_t bytes = MemoryManager::getTotalAllocatedMemory();
					double GB = double(bytes) / 1'000'000'000.0;

					ImGui::TableNextRow();
					ImGui::TableSetColumnIndex(0);
					ImGui::TextUnformatted("GPU Memory Allocated");

					string str = format("{:.1f} GB", GB);

					ImGui::TableSetColumnIndex(1);
					ImGui::TextUnformatted(str.c_str());
				}

				for(auto [label, value] : Runtime::debugValues){
					ImGui::TableNextRow();
					ImGui::TableSetColumnIndex(0);
					ImGui::TextUnformatted(label.c_str());
					ImGui::TableSetColumnIndex(1);
					ImGui::TextUnformatted(value.c_str());
				}

				for(auto [label, value] : Runtime::debugValueList){
					ImGui::TableNextRow();
					ImGui::TableSetColumnIndex(0);
					ImGui::TextUnformatted(label.c_str());
					ImGui::TableSetColumnIndex(1);
					ImGui::TextUnformatted(value.c_str());
				}
				
				ImGui::EndTable();
			}

			//=======================================================
			//=======================================================
			//=======================================================
			ImGui::Text(" ");
			ImGui::Text("More Stats: ");
			if (ImGui::BeginTable("Settings", 2, flags)){

				// HEADER
				ImGui::TableSetupColumn("Label");
				ImGui::TableSetupColumn("Value");
				ImGui::TableHeadersRow();

				{ // FOVY
					ImGui::TableNextRow();
					ImGui::TableSetColumnIndex(0);
					ImGui::TextUnformatted("fovy");

					float deg = VKRenderer::camera->fovy;
					float rad = 3.1415 * deg / 180.0;
					ImGui::TableSetColumnIndex(1);
					string str = format("{:.1f} deg / {:.4f} rad", deg, rad);
					ImGui::TextUnformatted(str.c_str());
				}

				{ // ASPECT
					ImGui::TableNextRow();
					ImGui::TableSetColumnIndex(0);
					ImGui::TextUnformatted("aspect");

					ImGui::TableSetColumnIndex(1);
					string str = format("{:.3f}", VKRenderer::camera->aspect);
					ImGui::TextUnformatted(str.c_str());
				}
				
				{ // NEAR
					ImGui::TableNextRow();
					ImGui::TableSetColumnIndex(0);
					ImGui::TextUnformatted("near");

					ImGui::TableSetColumnIndex(1);
					string str = format("{:.3f}", VKRenderer::camera->near_);
					ImGui::TextUnformatted(str.c_str());
				}

				{ // Framebuffer Size
					ImGui::TableNextRow();
					ImGui::TableSetColumnIndex(0);
					ImGui::TextUnformatted("framebuffer size");

					ImGui::TableSetColumnIndex(1);
					string str = format("{} x {}", VKRenderer::width, VKRenderer::height);
					ImGui::TextUnformatted(str.c_str());
				}
				

				ImGui::EndTable();
			}

		}

		ImGui::End();
	
	}

}

void TextShadow(
	const char* text, 
	ImU32 col_text = IM_COL32(255, 255, 255, 255), 
	ImU32 col_shadow = IM_COL32(0, 0, 0, 100), 
	ImVec2 shadow_offset = ImVec2(1,1)
){
	ImDrawList* dl = ImGui::GetWindowDrawList();
	ImVec2 pos = ImGui::GetCursorScreenPos();

	// dl->AddText(pos + ImVec2(-1, 0), col_shadow, text);
	// dl->AddText(pos + ImVec2( 1, 0), col_shadow, text);
	// dl->AddText(pos + ImVec2( 0,-1), col_shadow, text);
	// dl->AddText(pos + ImVec2( 0, 1), col_shadow, text);

	dl->AddText(pos + ImVec2(-1, 1), col_shadow, text);
	dl->AddText(pos + ImVec2( 0, 1), col_shadow, text);
	dl->AddText(pos + ImVec2( 1, 1), col_shadow, text);

	dl->AddText(pos + ImVec2(-1, 0), col_shadow, text);
	// dl->AddText(pos + ImVec2(-0, 1), col_shadow, text);
	dl->AddText(pos + ImVec2( 1, 0), col_shadow, text);

	dl->AddText(pos + ImVec2(-1, -1), col_shadow, text);
	dl->AddText(pos + ImVec2( 0, -1), col_shadow, text);
	dl->AddText(pos + ImVec2( 1, -1), col_shadow, text);


	dl->AddText(pos, col_text, text);

	// advance cursor as if we had used ImGui::Text
	ImGui::Dummy(ImGui::CalcTextSize(text));
}

float CalcTextBlockWidth(const std::vector<std::string>& lines)
{
	float w = 0.0f;
	for (auto& s : lines)
		w = ImMax(w, ImGui::CalcTextSize(s.c_str()).x);
	return w;
}

/// Compact number: 12.3 K, 4.56 M, 1.23 B
static string formatCount(double value){
	const double magnitude = std::abs(value);
	if(magnitude >= 1e9){ return format("{:.2f} B", value / 1e9); }
	if(magnitude >= 1e6){ return format("{:.2f} M", value / 1e6); }
	if(magnitude >= 1e3){ return format("{:.1f} K", value / 1e3); }
	return format("{:.0f}", value);
}

/// Duration: 42 s, 3 min 05 s, 1 h 02 min
static string formatDuration(double seconds){
	if(!(seconds >= 0.0) || seconds > 359'999.0){ return "-"; }
	const uint64_t s = uint64_t(seconds + 0.5);
	if(s < 60){ return format("{} s", s); }
	if(s < 3600){ return format("{} min {:02} s", s / 60, s % 60); }
	return format("{} h {:02} min", s / 3600, (s % 3600) / 60);
}

/// The overlay: the few values to watch while a cloud loads (every other value is in the Stats widget)
///  - points / voxels of the nodes being updated (resident on the device),
///  - points / voxels drawn (whole nodes of the level of detail),
///  - points / voxels of the whole octree,
///  - the points left to load (progress bar) and the loading rate
void CuRast::makeDirectStats(){
	auto editor = CuRast::instance;

	if(CuRastSettings::showOverlay){

		ImGuiWindowFlags flags =
			ImGuiWindowFlags_NoResize |
			ImGuiWindowFlags_NoMove |
			ImGuiWindowFlags_NoScrollbar |
			ImGuiWindowFlags_NoScrollWithMouse |
			ImGuiWindowFlags_NoCollapse |
			ImGuiWindowFlags_NoSavedSettings |
			ImGuiWindowFlags_NoNav |
			ImGuiWindowFlags_NoBringToFrontOnFocus;

		const LoaderProgress progress = LoaderGpuVersion::loadingProgress();

		auto row = [](const char* label, uint64_t points, uint64_t voxels){
			return format("{:<10}{:>16L} points {:>14L} voxels", label, points, voxels);
		};
		// Renderer: what is drawn, the render cache, the streaming (see renderer.h)
		const RendererStats& render_stats = OctreeRenderer::stats;
		const CRenderStats& lod = render_stats.device;
		const double page_mb = double(RENDER_PAGE_BYTES) / (1024.0 * 1024.0);
		vector<string> lines = {
			row("Updating", GpuVersionUI::currentNbPoints, GpuVersionUI::currentNbVoxels),
			row("Drawn", lod.nb_drawn_points, lod.nb_drawn_voxels),
			row("Total", GpuVersionUI::nbTotalPoints, GpuVersionUI::nbTotalVoxels),
			format("{:<10}{:>7.0f} / {:.0f} MB   {} nodes drawn ({} coarse, {} forced)   voxels <= {:.1f} px",
				"Cache", double(lod.nb_used_pages) * page_mb, double(lod.nb_pages) * page_mb,
				lod.nb_drawn_nodes, lod.nb_drawn_coarse_nodes, lod.nb_drawn_forced,
				lod.threshold / float(OocSimLodSettings::GRID_SIZE_PER_DIMENSION)),
			format("{:<10}{} octants where a node's voxels miss its child's   voxels lost: {} (MAX_VOXELS_PER_NODE)",
				"Coverage", lod.nb_deficient_octants, lod.nb_dropped_voxels),
			format("{:<10}{:.1f} / {:.1f} M used (peak {:.1f} M)   samples dropped: {}   updates cache keeps {}",
				"Bricks", double(lod.bricks_used) * 1e-6, double(lod.bricks_total) * 1e-6, double(lod.bricks_peak) * 1e-6,
				lod.nb_dropped_cells, lod.updates_cache_kept),
			format("{:<10}{:>7.1f} MB/s   {} requests   {} nodes loading",
				"Stream", render_stats.upload_bytes_per_second / (1024.0 * 1024.0), lod.nb_requests, render_stats.nb_nodes_in_flight),
		};

		// Loading: progress bar of the points of the dropped files, then the rate
		const uint64_t remaining = progress.remaining();
		const bool is_loading = progress.nb_points_to_load > 0 && remaining > 0;
		string bar_text;
		if(progress.nb_points_to_load == 0){
			bar_text = "no file dropped";
		} else if(!is_loading){
			bar_text = format("done: {} points", formatCount(double(progress.nb_points_to_load)));
		} else {
			bar_text = format("{} of {} points loaded",
				formatCount(double(GpuVersionUI::nbTotalPoints)), formatCount(double(progress.nb_points_to_load)));
		}
		string rate_line = format("{:<10}{}/s", "Rate", formatCount(progress.points_per_second));
		if(is_loading && progress.points_per_second > 0.0){
			rate_line += format("   (about {} left)", formatDuration(double(remaining) / progress.points_per_second));
		}
		if(progress.nb_points_skipped > 0){
			rate_line += format("   {} points skipped (load errors)", formatCount(double(progress.nb_points_skipped)));
		}

		const ImGuiStyle& style = ImGui::GetStyle();
		const string loading_label = format("{:<10}", "Loading");
		const float label_width = ImGui::CalcTextSize(loading_label.c_str()).x;
		vector<string> all_lines = lines;
		all_lines.push_back(rate_line);
		const ImVec2 padding = ImVec2(10.0f, 8.0f);
		const float width = 2.0f * padding.x
			+ std::max(CalcTextBlockWidth(all_lines), label_width + ImGui::CalcTextSize(bar_text.c_str()).x + 40.0f);
		// The text lines and the progress bar (a frame), separated by the item spacing (no padding)
		const int numTextLines = int(all_lines.size());
		// + the title bar and the padding
		const float height =
			numTextLines * ImGui::GetTextLineHeight() + ImGui::GetFrameHeight() +
			numTextLines * style.ItemSpacing.y +
			ImGui::GetFrameHeight() + 2.0f * padding.y;

		ImGui::SetNextWindowPos({10, 170}, ImGuiCond_Always);
		ImGui::SetNextWindowSize({width, height}, ImGuiCond_Always);
		ImGui::SetNextWindowBgAlpha(0.6f);

		ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
		ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, padding);

		if(ImGui::Begin("Overlay##StatsDirect", nullptr, flags)){
			for(const string& line : lines){
				TextShadow(line.c_str());
			}

			TextShadow(loading_label.c_str());
			ImGui::SameLine(0.0f, 0.0f);
			ImGui::PushStyleColor(ImGuiCol_PlotHistogram, is_loading
				? ImVec4(0.06f, 0.53f, 0.98f, 0.9f)
				: ImVec4(0.20f, 0.70f, 0.30f, 0.9f));
			ImGui::ProgressBar(is_loading ? progress.fraction() : (progress.nb_points_to_load > 0 ? 1.0f : 0.0f),
				ImVec2(-FLT_MIN, 0.0f), bar_text.c_str());
			ImGui::PopStyleColor(1);

			TextShadow(rate_line.c_str());
		}

		ImGui::End();

		ImGui::PopStyleVar(2);

	}

}